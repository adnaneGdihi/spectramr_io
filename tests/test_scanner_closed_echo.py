"""The closed form of the fast spin echo against the sequence engine and analytic trains, the 3-D
writer, and every refusal by name. SIMULATED data."""

import dataclasses
import hashlib
import math

import numpy as np
import pytest
import torch
from _error_problems import HEAD, blob_maps, relative
from _pulse_helpers import maps as full_maps
from _twin_helpers import uniform_maps
from spectramr_io import patient_motion as pm
from spectramr_io import scanner_closed_echo
from spectramr_io.digitiser import Digitiser
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_encoding import encode, volume_kspace
from spectramr_io.sequence_library import parsed_sequence, write_sequence

N, NZ, SLAB = 16, 4, 16.0
BASE = {
    "matrix": (N, N), "fov_mm": (224.0, 224.0), "slice_mm": SLAB, "partitions": NZ,
    "tr_ms": 3000.0, "te_ms": 40.0, "echo_train": 8, "echo_spacing_ms": 10.0, "dummies": 3,
}  # fmt: skip
KW = {"matrix": (NZ, N, N), "slab_mm": SLAB, "noise_seed": None}
VARIABLE = [140.0, 110.0, 90.0, 95.0, 100.0, 110.0, 120.0, 130.0]


def devices():
    return ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def text(**kw):
    return write_sequence("fast_spin_echo", **(BASE | kw))


def written(**kw):
    return read_pulseq(text(**kw).encode())


def layers(device="cpu"):
    out = []
    for i in range(NZ):
        m = blob_maps(N, d=(i * 0.004, 0.0), t1=600.0 + 80 * i, t2=60.0 + 20 * i)
        m.ppm = m.ppm + 0.2 * i
        m.slice_mm = SLAB / NZ
        for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
            setattr(m, name, getattr(m, name).to(device))
        out.append(m)
    return out


def scanner(device):
    y = torch.linspace(-1, 1, 2 * N, device=device)
    b0 = (30.0 * y[:, None] + 10.0 * y[None, :]).float()
    return dataclasses.replace(HEAD, n_coils=2, coil_seed=3, b0_hz=b0, b1_scale=1.0 + 0.2 * b0 / 40)


def test_the_slice_files_are_those_of_before_partitions():
    base = {"matrix": (32, 32), "fov_mm": (224.0, 224.0), "slice_mm": 5.0}
    out = write_sequence(
        "fast_spin_echo", **base, tr_ms=3000, te_ms=40, echo_train=8, echo_spacing_ms=10
    )
    assert hashlib.sha256(out.encode()).hexdigest() == (
        "0f57c48cd9c1427b082a6f3907040ba43a48ca41540e1f6365a6595f7c2b615c"
    )


@pytest.mark.parametrize(
    "te, options, digest",
    [(40, {}, "42aa18b7e18462fc6c1c4c9302856eb22c5bd4f0c1489d1a38d42f2d1f3adb39"),
     (10, {}, "32caf2d1d39730f1465ac66b4f285e363d4883f3addb813f3ef278ec4a3e2ef8"),
     (80, {"refocus_deg": 150, "selective": False, "ti_ms": 800.0},
      "d7e8e0d461ca18435093a9654e4342cf75260a8214beb02e29c5082b1facb67c")],
)  # fmt: skip
def test_the_radial_order_is_the_default_and_its_files_are_unchanged(te, options, digest):
    for named in ({}, {"view_order": "radial"}):
        out = text(te_ms=float(te), **options, **named)
        assert hashlib.sha256(out.encode()).hexdigest() == digest


def test_the_linear_order_reads_its_centre_at_the_echo_time_and_rises_with_ky():
    for centre in (2, 4, 7):
        code = encode(text(te_ms=10.0 * centre, view_order="linear"))
        assert code.te_ms == pytest.approx(10.0 * centre, abs=0.02)
        k = code.k.reshape(-1, N, 3)[:, N // 2]
        ky = np.rint(k[:, 1] * 0.224).astype(int) + N // 2
        kz = np.rint(k[:, 2] * SLAB * 1e-3).astype(int) + NZ // 2
        assert sorted(kz * N + ky) == list(range(NZ * N))
        echo = np.tile(np.arange(8), len(ky) // 8)
        assert echo[(ky == N // 2) & (kz == NZ // 2)] == [centre - 1]
        by_ky = echo[np.lexsort((kz, ky))]
        steps = np.diff(by_ky)
        assert np.count_nonzero(~np.isin(steps, [0, 1])) == 1  # the one wrap


def test_a_slice_read_linearly_wraps_where_a_clinical_train_was_seen_to():
    # 396 lines in trains of 22 with the centre at echo 11: the border seen in raw data lies after the first 18 lines.
    seq = read_pulseq(write_sequence(
        "fast_spin_echo", matrix=(396, 32), fov_mm=(226.82, 440.0), slice_mm=5.0, dwell_us=20.0, tr_ms=6190.0,
        te_ms=112.86, echo_train=22, echo_spacing_ms=10.26, view_order="linear", dummies=0,
    ).encode())  # fmt: skip
    ky = [round(float(e.k[16, 1]) * 0.22682) + 198 for e in seq.timeline()]
    echo = np.empty(396, int)
    echo[ky] = np.tile(np.arange(1, 23), 18)
    assert echo.tolist() == [22] * 18 + [e for e in range(1, 22) for _ in range(18)]
    assert echo[198] == 11


def _ripple(view_order, n=32, nz=8, depth=24.0):
    """Standard deviation in the core of a flat ellipsoid of its image over the one without T2
    decay (which holds the truncation ripple), over the mean. 16 echoes, TE at the eighth."""
    y, x = torch.meshgrid(*[(torch.arange(2 * n) + 0.5) / (2 * n) - 0.5] * 2, indexing="ij")
    images = []
    for t2 in (80.0, 1e7):
        stack = []
        for i in range(nz):
            m = uniform_maps(n, n, t1=800.0, t2=t2, pd=1.0, adc=0.0)
            z = (i + 0.5) / nz - 0.5
            m.pd = m.pd * ((z / 0.4) ** 2 + (y / 0.35) ** 2 + (x / 0.3) ** 2 < 1.0)
            m.slice_mm = depth / nz
            stack.append(m)
        seq = written(
            matrix=(n, n), slice_mm=depth, partitions=nz, te_ms=64.0, dummies=4, echo_train=16, echo_spacing_ms=8.0,
            refocus_deg=150.0 if t2 < 1e3 else 180.0, view_order=view_order,
        )  # fmt: skip
        head = dataclasses.replace(HEAD, n_coils=1, coil_seed=None)
        got = scan_volume(
            seq, stack, head, matrix=(nz, n, n), slab_mm=depth, noise_seed=None, ideal_spoiling=True
        )
        k = volume_kspace(got.signal, got.k, (nz, n, n))[0]
        images.append(torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(k))).abs())
    core = slice(nz // 2 - 1, nz // 2 + 1), slice(3 * n // 8, 5 * n // 8), slice(13 * n // 32, 19 * n // 32)
    ratio = images[0][core] / images[1][core]
    return float(ratio.std() / ratio.mean())


def test_the_linear_order_leaves_less_ripple_than_the_radial_one():
    assert _ripple("linear") < 0.5 * _ripple("radial")


def test_the_volume_covers_ky_kz_with_the_centre_at_the_echo_time():
    for centre in (1, 4, 8):
        code = encode(text(te_ms=10.0 * centre))
        assert code.sequence.signature == "verified" and code.echo_train == 8
        assert code.te_ms == pytest.approx(10.0 * centre, abs=0.02)
        assert code.tr_ms == pytest.approx(3000.0, abs=1e-6)
        k = code.k.reshape(-1, N, 3)
        row = np.rint(k[:, N // 2, 1] * 0.224).astype(int) + N // 2
        slab = np.rint(k[:, N // 2, 2] * SLAB * 1e-3).astype(int) + NZ // 2
        assert sorted(slab * N + row) == list(range(NZ * N))
        # Echo by echo the lines of a shot: the innermost group is read at the centre echo.
        radius = np.hypot(k[:, N // 2, 1] * 0.224 / N, k[:, N // 2, 2] * SLAB * 1e-3 / NZ)
        mean = radius.reshape(-1, 8).mean(0)
        assert mean.argmin() == centre - 1


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    "options",
    [{"refocus_deg": 180.0}, {"refocus_deg": VARIABLE}, {"refocus_deg": 150.0, "selective": False},
     {"refocus_deg": 150.0, "ti_ms": 800.0}, {"refocus_deg": 150.0, "view_order": "linear"}],
    ids=["180", "variable", "nonselective", "inversion", "linear"],
)  # fmt: skip
def test_the_closed_train_is_the_played_train(device, options):
    seq, stack, at = written(**options), layers(device), scanner(device)
    got = scan_volume(seq, stack, at, **KW)
    want = play_volume(seq, stack, at, min_amplitude=1e-4, **KW)
    assert got.signal.device.type == device and got.samples == want.samples
    np.testing.assert_allclose(got.k, want.k, atol=1e-6)
    assert relative(got.signal.cpu(), want.signal.cpu()) < 1e-2


@pytest.mark.parametrize("angle", [150.0, 120.0])
def test_what_a_pulse_stores_and_the_next_returns_has_the_sign_of_the_play(angle):
    """At five T1 nothing is left of the last repetition that the closed form drops, and the sign shows."""
    seq = parsed_sequence(
        "fast_spin_echo", matrix=(16, 16), fov_mm=(160.0, 160.0), slice_mm=5.0, tr_ms=1500.0, te_ms=20.0,
        echo_train=4, echo_spacing_ms=10.0, refocus_deg=angle, dummies=2, ideal_spoiling=True,
    )  # fmt: skip
    maps, scanner = full_maps(t1=300.0, t2=100.0), ScannerCondition(1.5, n_coils=1, coil_seed=None)
    kw = {"matrix": (1, 16, 16), "slab_mm": 5.0, "noise_seed": None}
    played = play_volume(seq, [maps], scanner, min_amplitude=1e-3, **kw).signal
    limit = 0.2 * {150.0: 1.1e-5, 120.0: 9.3e-5}[angle]  # of the error with the other sign
    assert relative(scan_volume(seq, [maps], scanner, **kw).signal, played) < limit


@pytest.mark.parametrize("device", devices())
def test_a_field_spread_fades_a_train_only_between_its_echoes(device):
    seq, stack, at = written(refocus_deg=150.0), layers(device), scanner(device)
    spread = torch.zeros((3, 2 * N, 2 * N), device=device)
    spread[2] = 2000.0
    faded = dataclasses.replace(at, b0_spread_hz=spread)
    got = scan_volume(seq, stack, faded, **KW).signal.cpu()
    want = play_volume(seq, stack, faded, min_amplitude=1e-4, **KW).signal.cpu()
    plain = scan_volume(seq, stack, at, **KW).signal.cpu()
    assert relative(got, want) < 1e-2
    # Every echo refocuses the spread, so the samples at the echo keep the signal of the plain scan.
    lines, before = got.unflatten(1, (-1, N)), plain.unflatten(1, (-1, N))
    assert relative(lines[..., N // 2], before[..., N // 2]) < 1e-2
    assert relative(lines[..., 0], before[..., 0]) > 0.05


def test_a_180_train_decays_with_t2_and_the_lines_come_back_in_grid_order():
    t1, t2 = 700.0, 80.0
    m = uniform_maps(N, N, t1=t1, t2=t2, pd=1.0, adc=0.0)
    m.slice_mm = SLAB / NZ
    head = dataclasses.replace(HEAD, n_coils=1, coil_seed=None)
    seq = written(dummies=4)
    got = scan_volume(seq, [m] * NZ, head, **KW)
    k = volume_kspace(got.signal, got.k, (NZ, N, N))
    centre = abs(complex(k[0, NZ // 2, N // 2, N // 2])) / math.sqrt(NZ * N * N)
    mz = 1.0 - math.exp(-(3000.0 - 80.0) / t1)
    assert centre == pytest.approx(mz * math.exp(-40.0 / t2), rel=0.02)


def test_a_second_scan_reads_the_sequence_once_and_is_the_first(monkeypatch):
    seq, stack = written(), layers()
    first = scan_volume(seq, stack, HEAD, **KW)

    def reads_again(*_):
        raise AssertionError("the sequence is read again")

    monkeypatch.setattr(scanner_closed_echo, "_is_echo_train", reads_again)
    monkeypatch.setattr(scanner_closed_echo, "_read_echo_train", reads_again)
    second = scan_volume(seq, stack, HEAD, **KW)
    assert torch.equal(first.signal, second.signal)
    np.testing.assert_array_equal(first.k, second.k)


def test_what_the_closed_train_leaves_out_is_refused_by_name():
    seq, stack = written(), layers()
    for change, match in (
        ({"errors": ScannerErrors(slice_profile="bloch")}, "slice_profile"),
        ({"concomitant": True}, "concomitant"),
    ):
        with pytest.raises(ValueError, match=match):
            scan_volume(seq, stack, dataclasses.replace(HEAD, **change), **KW)
    for m in stack:
        m.t2_ms = m.t2_ms * 20
    with pytest.raises(ValueError, match="survives"):
        scan_volume(seq, stack, HEAD, **KW)
    scan_volume(seq, stack, HEAD, ideal_spoiling=True, **KW)
    with pytest.raises(ValueError, match="transient"):
        scan_volume(written(dummies=0), layers(), HEAD, **KW)


@pytest.mark.parametrize("device", devices())
def test_picked_lines_fat_suppression_and_the_digitiser(device):
    seq, stack, at = written(), layers(device), scanner(device)
    whole = scan_volume(seq, stack, at, **KW)
    lines = [40, 3, 17]
    some = scan_volume(seq, stack, at, lines=lines, **KW)
    want = whole.signal.unflatten(1, (-1, N))[:, lines].flatten(1)
    assert relative(some.signal.cpu(), want.cpu()) < 1e-6
    np.testing.assert_allclose(some.k, whole.k.reshape(-1, N, 3)[lines].reshape(-1, 3))
    faded = dataclasses.replace(at, errors=ScannerErrors(fat_suppression=1.0))
    for m in stack:
        m.ppm = torch.full_like(m.ppm, -3.4)
    less = scan_volume(seq, stack, faded, **KW).signal
    assert less.abs().max() < scan_volume(seq, stack, at, **KW).signal.abs().max()
    coarse = dataclasses.replace(at, digitiser=Digitiser(bits=6))
    assert not torch.equal(scan_volume(seq, stack, coarse, **KW).signal, whole.signal)


def test_a_beating_patient_is_imaged_line_by_line_as_the_engine_plays_it():
    seq, at = written(), scanner("cpu")
    still = layers()
    moved = layers()
    for m in moved:
        m.pd = torch.roll(m.pd, 2, -1)
        for name in ("t1_ms", "t2_ms", "adc", "ppm"):
            setattr(m, name, torch.roll(getattr(m, name), 2, -1))

    def render(phase):
        return still if phase == (0.0, 0.0) else moved

    beat = pm.Physiology(None, pm.Heartbeat(7000.0, 0.0), levels=2)
    got = pm.scan_moving_volume(seq, render, at, beat, **KW)
    want = pm.scan_moving_volume(seq, render, at, beat, image=play_volume, **KW)
    assert relative(got.signal, want.signal) < 1e-2
    assert relative(got.signal, scan_volume(seq, still, at, **KW).signal) > 0.05


def test_what_the_writer_cannot_play_is_refused_by_name():
    for options, match in (
        ({"echo_train": 7}, "divide"),
        ({"refocus_deg": [180.0] * 7}, "one angle or 8"),
        ({"refocus_deg": [200.0] * 8}, "refocus_deg"),
        ({"partitions": 3}, "partitions"),
        ({"partitions": None, "selective": False}, "selective"),
        ({"selective": 0}, "selective"),
        ({"view_order": "spiral"}, "unknown view_order"),
        ({"view_order": "linear", "te_ms": 10.0}, "view_order linear needs te_ms"),
        ({"view_order": "linear", "te_ms": 80.0}, "view_order linear needs te_ms"),
    ):
        with pytest.raises(ValueError, match=match):
            text(**options)
