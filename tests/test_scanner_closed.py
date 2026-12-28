"""The closed form against the sequence engine, the mirrored bins of a slice profile against the
unpaired layers, and every refusal by name. SIMULATED data."""

import dataclasses

import numpy as np
import pytest
import torch
from _error_problems import FOV, HEAD, PULSE, RAMP, blob_maps, relative
from _sequence_helpers import CRUSH, Builder
from _twin_helpers import sequence
from spectramr_io.patient_twin import PatientSpec, render_patient
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import play, scan
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import write_sequence
from spectramr_io.tissue_dephasing import with_r2_prime

N, NZ = 16, 4
SLICE = 4.0
TR = 1_000_000


def devices():
    return ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def volume_gre(flip=35.0, *, tr=TR, dummies=1, kz_left=0.0):
    """Spoiled 3-D gradient echo, every ``(kz, ky)``; ``kz_left`` cycles/m stays at the readout."""
    b, half = Builder(), (N / 2 + 0.5 + RAMP / 20 / 2) / FOV
    lines = [(kz, ky) for kz in range(NZ) for ky in range(N)]
    for i, (kz, ky) in enumerate([*lines[:dummies], *lines]):
        z = (kz - NZ // 2) / (NZ * SLICE * 1e-3) + kz_left
        b.pulse(flip)
        b.grad(1000, x=-half, y=(ky - N // 2) / FOV, z=z)
        b.wait(2000)
        if i < dummies:
            b.wait(N * 20 + 2 * RAMP)
        else:
            b.read(N, 20, FOV)
        b.grad(1000, y=-(ky - N // 2) / FOV, z=CRUSH * 2 - z)
        b.wait(tr - PULSE - 4000 - N * 20 - 6 * RAMP)
    return b.sequence()


def layers(device="cpu", count=NZ):
    out = []
    for i in range(count):
        m = blob_maps(N, d=(i * 0.004, 0.0), t1=200.0 + 30 * i, t2=40.0)
        m.ppm = m.ppm + 0.5 * i
        m.slice_mm = SLICE
        for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
            setattr(m, name, getattr(m, name).to(device))
        out.append(m)
    return out


def fields(device):
    y = torch.linspace(-1, 1, 2 * N, device=device)
    b0 = (40.0 * y[:, None] + 10.0 * y[None, :]).float()
    return dataclasses.replace(HEAD, n_coils=2, coil_seed=3, b0_hz=b0, b1_scale=1.0 + 0.2 * b0 / 50)


@pytest.mark.parametrize("device", devices())
def test_the_closed_volume_is_the_played_volume(device):
    seq, stack, scanner = volume_gre(), layers(device), fields(device)
    kw = {"matrix": (NZ, N, N), "slab_mm": NZ * SLICE, "noise_seed": 7, "offset_mm": 3.0}
    want = play_volume(seq, stack, scanner, min_amplitude=1e-6, **kw)
    got = scan_volume(seq, stack, scanner, **kw)
    assert got.signal.device.type == device and got.samples == want.samples
    np.testing.assert_allclose(got.k, want.k, atol=1e-6)
    np.testing.assert_allclose(got.noise_std, want.noise_std, rtol=1e-12)
    assert relative(got.signal.cpu(), want.signal.cpu()) < 1e-4
    quiet = scan_volume(seq, stack, scanner, **(kw | {"noise_seed": None})).signal
    assert relative(quiet.cpu(), got.signal.cpu()) > 1e-3


@pytest.mark.parametrize("device", devices())
def test_the_closed_slice_profile_is_the_played_one(device):
    seq, maps, scanner = sequence(ny=N, nx=N, tr_ms=3000), layers(device)[1], fields(device)
    scanner = dataclasses.replace(
        scanner, errors=ScannerErrors(slice_profile="bloch", slice_bins=45)
    )
    want = play(seq, maps, scanner, matrix=(N, N), noise_seed=None, min_amplitude=1e-6).signal
    got = scan(seq, maps, scanner, noise_seed=None)
    assert got.method == "closed" and got.kspace.shape == (2, N, N)
    assert relative(got.kspace.flatten(1).cpu(), want.cpu()) < 5e-3
    plain = scan(seq, maps, dataclasses.replace(scanner, errors=None), noise_seed=None).kspace
    assert relative(plain.cpu(), got.kspace.cpu()) > 0.05


@pytest.mark.parametrize("delay_us", [0.0, 30.0])
def test_mirrored_bins_are_the_unpaired_layers(delay_us):
    """A 2-D play pairs the layers at +-z of a symmetric profile; a volume of one voxel does not.
    A z gradient delay leaves a kz at the readout, so the pair's phases do not cancel."""
    seq = family("gradient_echo", tr_ms=20.0, te_ms=8.0, flip_deg=25.0, dummies=2)
    maps = layers()[0]
    maps.slice_mm = 8.0
    errors = ScannerErrors(
        slice_profile="bloch", slice_bins=7, gradient_delay_us=(0.0, 0.0, delay_us)
    )
    scanner = dataclasses.replace(fields("cpu"), errors=errors)
    got = play(seq, maps, scanner, matrix=(N, N), noise_seed=None, offset_mm=7.0).signal
    width = 8.0 * errors.slice_extent
    bins = [dataclasses.replace(maps, slice_mm=width / 7) for _ in range(7)]
    want = play_volume(
        seq, bins, scanner, matrix=(1, N, N), slab_mm=width, noise_seed=None, offset_mm=7.0
    ).signal
    assert relative(got, want * errors.slice_extent) < 1e-5


def test_a_transverse_magnetisation_that_survives_is_refused_unless_assumed_spoiled():
    stack = layers(count=1)
    seq = family("gradient_echo", tr_ms=20.0, te_ms=8.0, flip_deg=40.0, dummies=200)
    kw = {"matrix": (1, N, N), "slab_mm": SLICE, "noise_seed": None}
    with pytest.raises(ValueError, match="survives"):
        scan_volume(seq, stack, HEAD, **kw)
    assumed = scan_volume(seq, stack, HEAD, ideal_spoiling=True, **kw).signal
    assert relative(assumed, play_volume(seq, stack, HEAD, **kw).signal) > 0.02
    with pytest.raises(TypeError, match="ideal_spoiling"):
        scan_volume(seq, stack, HEAD, ideal_spoiling=1, **kw)
    ideal = dataclasses.replace(seq, ideal_spoiling=True)
    assert torch.equal(scan_volume(ideal, stack, HEAD, **kw).signal, assumed)


def test_the_way_out_that_the_refusal_names_works_for_a_slice():
    seq = family("gradient_echo", tr_ms=20.0, te_ms=8.0, flip_deg=40.0, dummies=200)
    spec, kw = PatientSpec("brain", "healthy", 0), {"matrix": N, "fov_mm": 224.0, "field_t": 3.0}
    maps = with_r2_prime(render_patient(spec, **kw))
    with pytest.raises(
        ValueError, match=r"survives.*read with ideal_spoiling=True \(read_pulseq\)"
    ):
        scan(seq, maps, HEAD, noise_seed=None)
    ideal = dataclasses.replace(seq, ideal_spoiling=True)
    assert scan(ideal, maps, HEAD, noise_seed=None).kspace.abs().max() > 0


def family(name, **kw):
    base = {"matrix": (N, N), "fov_mm": (224.0, 224.0), "slice_mm": 8.0}
    return read_pulseq(write_sequence(name, **(base | kw)).encode())


@pytest.mark.parametrize(
    "seq, message",
    [
        (lambda: family("echo_planar", te_ms=30.0), "more than one readout"),
        (lambda: family("inversion_recovery", tr_ms=3000.0, te_ms=20.0, ti_ms=500.0), "inversion"),
        (lambda: family("balanced_ssfp", tr_ms=8.0, flip_deg=40.0), "not spoiled"),
        (lambda: family("gradient_echo", tr_ms=10.0, te_ms=5.0, flip_deg=10.0, dummies=0),
         "transient"),
    ],
)  # fmt: skip
def test_what_the_closed_form_cannot_serve_is_refused_by_name(seq, message):
    stack = layers(count=1)
    with pytest.raises(ValueError, match=message):
        scan_volume(seq(), stack, HEAD, matrix=(1, N, N), slab_mm=SLICE, noise_seed=None)


def test_the_library_writes_a_3d_gradient_echo_that_the_closed_volume_reads():
    seq = family(
        "gradient_echo",
        tr_ms=60.0,
        te_ms=8.0,
        flip_deg=20.0,
        partitions=NZ,
        dummies=64,
        slice_mm=NZ * SLICE,
    )
    stack = layers()
    kw = {"matrix": (NZ, N, N), "slab_mm": NZ * SLICE, "noise_seed": None}
    got = scan_volume(seq, stack, HEAD, ideal_spoiling=True, **kw)
    assert len(got.samples) == NZ * N
    kz = np.asarray(got.k)[:, 2].reshape(NZ, N, N)
    np.testing.assert_allclose(
        kz[:, 0, 0], (np.arange(NZ) - NZ // 2) / (NZ * SLICE * 1e-3), atol=1e-6
    )
    want = play_volume(seq, stack, HEAD, min_amplitude=1e-6, **kw).signal
    assert relative(got.signal, want) < 0.3  # TR 60 ms: the transverse magnetisation survives
    with pytest.raises(ValueError, match="partitions"):
        family("gradient_echo", tr_ms=60.0, te_ms=8.0, flip_deg=20.0, partitions=3)
