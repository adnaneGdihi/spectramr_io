"""The phase-contrast scan against the truth of a plug-flow vessel, and its gradient moments."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import coverage, flow_moments, gpu, sequence_entries, sequence_library
from spectramr_io import patient_twin as pt
from spectramr_io.flow_moments import echo_moments
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.phase_contrast import acquire_phase_contrast, reconstruct_velocity
from spectramr_io.pulseq import read_pulseq
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import write_sequence
from spectramr_io.velocity_field import VelocityField

N, FOV = 32, 320.0
DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
SCANNER = ScannerCondition(3.0, 2, coil_seed=1, snr0=50.0)
SCAN = {"matrix": (N, N), "tr_ms": 25.0, "te_ms": 8.0, "flip_deg": 20.0, "noise_seed": None,
        "dummies": 100}  # fmt: skip


def vessel(velocity=(0.0, 0.0, 40.0), device="cpu", alone=True):
    """A round plug-flow vessel of radius 40 mm, on whole voxels, ``alone`` or in the abdomen."""
    spec = pt.PatientSpec("abdomen", "healthy", 1, tissue_cv=0.0)
    maps = pt.render_patient(spec, matrix=N, fov_mm=FOV, field_t=3.0, device=device)
    h, w = maps.pd.shape
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    inside = (((y - 32) ** 2 + (x - 32) ** 2) <= 8**2).to(maps.pd.device)
    code = maps.label_names.index("blood")
    fill = lambda t, v: torch.where(inside, torch.full_like(t, v), t)  # noqa: E731
    maps = replace(
        maps, labels=fill(maps.labels, code), pd=fill(maps.pd, 1.0), t1_ms=fill(maps.t1_ms, 1900.0),
        t2_ms=fill(maps.t2_ms, 250.0), ppm=fill(maps.ppm, 0.0),
    )  # fmt: skip
    if alone:
        maps = replace(maps, pd=torch.where(inside, maps.pd, torch.zeros_like(maps.pd)))
    v = torch.zeros((3, h, w), device=maps.pd.device)
    for a in range(3):
        v[a][inside] = velocity[a]
    others = maps.labels == code
    v[:, others & ~inside] = 0
    return replace(maps, flow=VelocityField(v, inflow=False)), inside


def core(scan):
    """The voxels wholly inside the drawn vessel."""
    y, x = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
    return ((y - 16) ** 2 + (x - 16) ** 2 <= 2**2).to(scan.kspace.device)


def measured(v_true, venc, axes=("z",), alone=True, **kw):
    maps, _ = vessel(v_true, alone=alone)
    scan = acquire_phase_contrast(maps, SCANNER, venc_cm_s=venc, axes=axes, **(SCAN | kw))
    return scan, reconstruct_velocity(scan)


@pytest.mark.parametrize("reference", ["compensated", "opposite"])
def test_venc_follows_from_the_played_moments(reference):
    scan, v = measured((0.0, 0.0, 40.0), 100.0, reference=reference)
    assert scan.venc_cm_s == pytest.approx(100.0, rel=1e-5)
    assert float(v[0, 0][core(scan)].median()) == pytest.approx(40.0, abs=0.05)


def test_linear_in_velocity_inverse_in_venc_reversed_and_wrapped():
    for v_true, venc, want in [(20, 100, 20), (60, 100, 60), (-60, 100, -60), (60, 200, 60),
                               (130, 100, -70)]:  # fmt: skip
        scan, v = measured((0.0, 0.0, float(v_true)), float(venc))
        assert float(v[0, 0][core(scan)].median()) == pytest.approx(want, abs=0.05), (v_true, venc)
        assert float(scan.velocity_cm_s[0, 0][core(scan)].mean()) == pytest.approx(v_true, rel=1e-5)


def test_the_four_point_scan_separates_the_axes():
    scan, v = measured((30.0, -20.0, 50.0), 120.0, axes=("x", "y", "z"), te_ms=9.0)
    assert scan.encodings == ("reference", "x", "y", "z")
    got = v[0][:, core(scan)].median(dim=1).values
    assert got.tolist() == pytest.approx([30.0, -20.0, 50.0], abs=2.0)


def test_among_static_tissue_the_vessel_reads_within_two_cm_s():
    scan, v = measured((0.0, 0.0, 40.0), 100.0, alone=False)
    assert float(v[0, 0][core(scan)].median()) == pytest.approx(40.0, abs=2.0)


def test_static_tissue_has_no_velocity_and_flow_off_changes_nothing():
    scan, v = measured((0.0, 0.0, 0.0), 100.0, alone=False)
    bright = scan.magnitude > 0.5 * scan.magnitude.max()
    assert float(v[0, 0][bright].abs().max()) < 1e-2
    assert not scan.velocity_cm_s.any()


def test_the_lobes_change_one_first_moment_only():
    kw = {"matrix": (N, N), "fov_mm": (FOV, FOV), "slice_mm": 8.0, "tr_ms": 25.0, "te_ms": 8.0,
          "flip_deg": 20.0, "venc_cm_s": 80.0, "venc_axis": "x", "dummies": 0}  # fmt: skip
    ref, enc = (
        echo_moments(
            read_pulseq(write_sequence("phase_contrast", venc_state=s, **kw).encode()), 3.0
        )[0]
        for s in ("reference", "encoded")
    )
    assert np.abs(ref[N // 2]).max() < 1e-6, "compensated at the central line"
    diff = enc - ref
    assert np.allclose(diff[:, 0], -1 / (2 * 0.8), rtol=1e-6)
    assert np.abs(diff[:, 1:]).max() < 1e-9


def test_a_cine_has_one_phase_per_frame_and_background_stays():
    maps, _ = vessel(alone=False)
    v = (
        maps.flow.velocity_cm_s.repeat(3, 1, 1, 1)
        * torch.tensor([1.0, 0.5, 0.25])[:, None, None, None]
    )
    maps = replace(maps, flow=VelocityField(v, heartbeat=Heartbeat(900.0), inflow=False))
    scan = acquire_phase_contrast(maps, SCANNER, venc_cm_s=100.0, **SCAN)
    got = reconstruct_velocity(scan)[:, 0][:, core(scan)].median(dim=1).values
    assert got.tolist() == pytest.approx([40.0, 20.0, 10.0], abs=2.0)
    cine = reconstruct_velocity(scan, unwrap=True, background_order=1, static=scan.magnitude > 0.5)
    assert cine.shape == (3, 1, N, N) and bool(torch.isfinite(cine).all())
    eddy = replace(SCANNER, errors=ScannerErrors(eddy=((0.01, 10.0),), eddy_merge_per_m=1.0))
    # Eddy currents multiply the states of the phase graph; fewer dummies and a coarser cut keep it small.
    bent = acquire_phase_contrast(
        maps, eddy, venc_cm_s=100.0, min_amplitude=1e-3, **(SCAN | {"dummies": 10})
    )
    bright = (bent.magnitude > 0.5 * bent.magnitude.max()) & ~bent.vessel_mask
    background = reconstruct_velocity(bent)[0, 0][bright]
    assert float(background.abs().max()) > 0.1, "eddy currents leave a velocity in static tissue"


@pytest.mark.parametrize("device", DEVICES)
def test_the_heart_phases_share_the_plays_and_equal_their_own_scans(monkeypatch, device):
    """Bit for bit what a scan of each frame gives, for one play of the object at rest and one of
    the blood per encoding."""
    maps, _ = vessel((20.0, 0.0, 40.0), device, alone=False)
    v = (
        maps.flow.velocity_cm_s
        * torch.tensor([1.0, 0.5, -0.25], device=device)[:, None, None, None]
    )
    maps = replace(maps, flow=VelocityField(v, heartbeat=Heartbeat(900.0)))
    kw = SCAN | {"venc_cm_s": 100.0, "axes": ("x", "z"), "dummies": 20}
    plays = []
    entry = coverage.TENSOR_OPS["scanner_twin:play"][device]
    count = lambda *a, **k: plays.append(k["coils"].shape[0]) or entry(*a, **k)  # noqa: E731
    with monkeypatch.context() as m:
        m.setitem(coverage.TENSOR_OPS["scanner_twin:play"], device, count)
        cine = acquire_phase_contrast(maps, SCANNER, **kw)
    # The coils times the blood at rest and the factors of three frames, at least one each.
    assert len(plays) == 2 * 3 and set(plays[::2]) == {2} and min(plays[1::2]) >= 2 * 4
    alone = [replace(maps, flow=replace(maps.flow, heartbeat=None, frame=i)) for i in range(3)]
    for i, one in enumerate(alone):
        own = acquire_phase_contrast(one, SCANNER, **kw)
        assert torch.equal(cine.kspace[i], own.kspace[0]), i
        assert torch.equal(cine.velocity_cm_s[i], own.velocity_cm_s[0])
    # A scan of one frame draws the noise of the first heart phase.
    noisy = [
        acquire_phase_contrast(m, SCANNER, **(kw | {"noise_seed": 11})) for m in (maps, alone[0])
    ]
    assert torch.equal(noisy[0].kspace[0], noisy[1].kspace[0])


@pytest.mark.parametrize("device", DEVICES)
def test_a_second_scan_reads_no_file_again_and_returns_the_same(monkeypatch, device):
    maps, _ = vessel((30.0, -20.0, 50.0), device)
    kw = SCAN | {"venc_cm_s": 110.0, "axes": ("x", "y", "z"), "te_ms": 9.0, "noise_seed": 3}
    first = acquire_phase_contrast(maps, SCANNER, **kw)
    moments = first.record["first_moments_cycles_s_per_m"]
    with monkeypatch.context() as m:
        m.setattr(sequence_library, "write_sequence", None)
        m.setattr(flow_moments, "_echo_moments", None)
        if device == "cuda":  # the CPU player keeps no plan
            m.setattr(sequence_entries, "_plan", None)
        again = acquire_phase_contrast(maps, SCANNER, **kw)
        with pytest.raises(TypeError):  # another venc is another file, asked for nowhere else
            acquire_phase_contrast(maps, SCANNER, **(kw | {"venc_cm_s": 117.0}))
    assert torch.equal(first.kspace, again.kspace) and first.venc_cm_s == again.venc_cm_s
    assert again.record["first_moments_cycles_s_per_m"] == moments
    # The kept moments are those of a file read anew, and a caller has its own copy.
    seq = sequence_library.parsed_sequence("gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV),
        slice_mm=8.0, tr_ms=25.0, te_ms=8.0, flip_deg=20.0, dummies=2)  # fmt: skip
    got, pulses = echo_moments(seq, 3.0)
    want = got.copy()
    got[:] = 0.0
    pulses[0]["excitation"] = None
    again, pulses = echo_moments(seq, 3.0)
    assert np.array_equal(again, want) and pulses[0]["excitation"] is True
    fresh, roles = flow_moments._echo_moments(seq, 3.0)
    assert np.array_equal(fresh, want) and len(roles) == len(pulses)


def test_scans_of_consecutive_seeds_share_no_noise():
    maps, _ = vessel()
    maps = replace(maps, flow=VelocityField(maps.flow.velocity_cm_s.repeat(2, 1, 1, 1),
                                            Heartbeat(900.0), inflow=False))  # fmt: skip
    kw = SCAN | {"venc_cm_s": 100.0}
    quiet, *noisy = (
        acquire_phase_contrast(maps, SCANNER, **(kw | {"noise_seed": s})).kspace
        for s in (None, 5, 6)
    )
    noise = torch.stack([k - quiet for k in noisy]).flatten(0, 2)
    assert len(noise) == 8  # two seeds, two heart phases, two encodings
    for a in range(8):
        for b in range(a):
            alike = (noise[a] * noise[b].conj()).sum().abs() / noise[a].abs().square().sum()
            assert float(alike) < 0.1, (a, b)


def test_the_noise_level_is_that_of_the_play():
    maps, _ = vessel()
    kw = SCAN | {"venc_cm_s": 100.0}
    clean = acquire_phase_contrast(maps, SCANNER, **kw)
    noisy = acquire_phase_contrast(maps, SCANNER, **(kw | {"noise_seed": 5}))
    assert noisy.noise_std.shape == (1, 2, N) and noisy.noise_std.dtype == np.float64
    assert np.array_equal(clean.noise_std, noisy.noise_std)
    seq = sequence_library.parsed_sequence(
        "phase_contrast", matrix=(N, N), fov_mm=maps.fov_mm, slice_mm=float(maps.slice_mm),
        tr_ms=25.0, te_ms=8.0, flip_deg=20.0, venc_cm_s=100.0, dummies=100, venc_state="reference",
    )  # fmt: skip
    out = play(seq, replace(maps, flow=None), SCANNER, matrix=(N, N), noise_seed=None)
    assert np.array_equal(noisy.noise_std[0, 0], out.noise_std)
    drawn = (noisy.kspace - clean.kspace)[0] / torch.as_tensor(noisy.noise_std[0])[:, None, :, None]
    assert float(torch.view_as_real(drawn).std()) == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"venc_cm_s": 2.0, "te_ms": 5.0}, "not reachable"),
        ({"tr_ms": 6.0}, "^tr_ms is .* too short"),
        ({"axes": ("x", "y"), "reference": "opposite"}, "one axis"),
        ({"axes": ("t",)}, "axes"),
        ({"reference": "none"}, "unknown reference"),
        ({"venc_state": "encoded"}, "sets"),
    ],
)
def test_refusals(kw, match):
    maps, _ = vessel()
    with pytest.raises(ValueError, match=match):
        acquire_phase_contrast(maps, SCANNER, **(SCAN | {"venc_cm_s": 100.0} | kw))


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
def test_cpu_and_cuda_agree():
    out = []
    for device in DEVICES:
        maps, _ = vessel(device=device)
        scan = acquire_phase_contrast(maps, SCANNER, venc_cm_s=100.0, **SCAN)
        out.append((scan.kspace.cpu(), reconstruct_velocity(scan, unwrap=False).cpu()))
    assert torch.allclose(out[0][0], out[1][0], atol=float(out[0][0].abs().max()) * 1e-4)


def test_ideal_spoiling_of_a_slice_leaves_the_signal_of_ernst():
    """Blood at rest of a long T2 at a short TR: what is left over from the pulse before adds to the signal, and with
    ``ideal_spoiling`` the signal is sin(a) (1 - E) / (1 - E cos(a)) exp(-TE / T2)."""
    maps, _ = vessel((0.0, 0.0, 0.0))
    kw = SCAN | {"venc_cm_s": 100.0, "min_amplitude": 1e-6, "dummies": 1500}
    plain = replace(maps, ppm=torch.zeros_like(maps.ppm))
    ideal, played = (
        acquire_phase_contrast(plain, SCANNER, ideal_spoiling=on, **kw) for on in (True, False)
    )
    assert ideal.record["ideal_spoiling"] is True and "ideal_spoiling" not in played.record
    one = replace(maps, t1_ms=torch.full_like(maps.t1_ms, 400.0))
    other = acquire_phase_contrast(
        replace(one, ppm=torch.zeros_like(maps.ppm)), SCANNER, ideal_spoiling=True, **kw
    )
    e, angle = (np.exp(-25.0 / t) for t in (1900.0, 400.0)), np.radians(20.0)
    want = [np.sin(angle) * (1 - x) / (1 - x * np.cos(angle)) for x in e]
    size = [float(s.kspace[0, 0].norm()) for s in (ideal, other, played)]
    assert size[1] / size[0] == pytest.approx(want[1] / want[0], rel=2e-3)
    assert abs(size[2] / size[0] - 1) > 0.02
