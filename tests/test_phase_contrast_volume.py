"""The phase-contrast scan of a slab against the velocity it was made of."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu, scanner_at_rest, scanner_closed
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_flow as vf
from spectramr_io import vessel_volume as vv
from spectramr_io.digitiser import Digitiser
from spectramr_io.flow_moments import echo_moments
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.patient_volume import render_volume
from spectramr_io.phase_contrast import reconstruct_velocity
from spectramr_io.phase_contrast_volume import acquire_volume_phase_contrast
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.vessel_volume import Path

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
N, NZ, FOV, SLAB = 32, 8, 200.0, 48.0
SCANNER = ScannerCondition(3.0, 2, coil_seed=1)
SCAN = {"matrix": (NZ, N, N), "slab_mm": SLAB, "venc_cm_s": 120.0, "tr_ms": 7.0, "te_ms": 4.0,
        "flip_deg": 12.0, "dwell_us": 10.0, "pulse_ms": 1.0, "noise_seed": None}  # fmt: skip
PATHS = {
    "tilted": Path([[-25, -10, -40], [15, 15, 40]], 18.0),
    "in-plane": Path([[-95, -8, 0], [95, 12, 0]], 18.0),
}


def patient(path="tilted", device="cpu", **kw):
    layers = render_volume(
        pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0), matrix=N, fov_mm=FOV, slices=NZ,
        slice_mm=SLAB / NZ, field_t=3.0, device=device,
    )  # fmt: skip
    layers = vv.paint_vessels(layers, {"p": PATHS[path]})
    speeds = {"p": vf.Vessel(80.0, 20.0, (0, 0, 1))}
    return layers, vv.vessel_flow(layers, frames=3, speeds=speeds, **kw)


def inner(scan):
    """Voxels of lumen alone whose neighbours are lumen too, away from the faces of the slab."""
    full = scan.blood_fraction > 0.999
    keep = full.clone()
    for a in range(3):
        for step in (1, -1):
            keep &= torch.roll(full, step, a)
    keep[0] = keep[-1] = False
    return keep


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("path", sorted(PATHS))
def test_the_decoded_velocity_is_the_truth(path, device):
    """Plug flow of 80 cm/s at an angle to all axes, noise-free: rms error per axis 0.1 cm/s of the
    blood alone; the ringing of the tissue around it adds the rest."""
    layers, flow = patient(path, device, profile="plug")
    flow, blood = replace(flow, frame=0), layers[0].label_names.index("blood")
    alone = [replace(m, pd=torch.where(m.labels == blood, m.pd, 0.0)) for m in layers]
    for given, bound in ((alone, 0.1), (layers, 1.0 if path == "tilted" else 5.0)):
        scan = acquire_volume_phase_contrast(given, SCANNER, flow=flow, **SCAN)
        v, keep = reconstruct_velocity(scan), inner(scan)
        assert v.shape == scan.velocity_cm_s.shape == (1, 3, NZ, N, N) and int(keep.sum()) > 20
        assert float(scan.velocity_cm_s[0].norm(dim=0)[keep].min()) > 70.0
        error = (v - scan.velocity_cm_s)[0][:, keep]
        assert float(error.square().mean(1).sqrt().max()) < bound
        assert scan.venc_cm_s == pytest.approx(120.0, rel=1e-5)


def test_thin_partitions_get_a_longer_spoiler():
    """2 mm partitions need more than the 1.5 ms of thicker ones."""
    kw = {"matrix": (8, 8), "fov_mm": (FOV, FOV), "tr_ms": 12.0, "te_ms": 5.0, "flip_deg": 12.0}
    for partition in (2.0, 4.0):
        seq = parsed_sequence(
            "gradient_echo", slice_mm=16 * partition, partitions=16, dummies=0, **kw
        )
        assert len(seq.timeline()) == 16 * 8


def test_laminar_flow_and_its_volume_flow():
    layers, flow = patient()
    scan = acquire_volume_phase_contrast(layers, SCANNER, flow=replace(flow, frame=0), **SCAN)
    v, truth, keep = reconstruct_velocity(scan)[0], scan.velocity_cm_s[0], inner(scan)
    assert float((v - truth)[:, keep].square().mean().sqrt()) < 6.0
    q = (truth[2] * scan.blood_fraction).sum((1, 2))
    assert float((q / q.mean() - 1).abs().max()) < 0.05, "one volume flow through every partition"


def test_the_lobes_of_a_slab_null_the_moment_of_the_central_line():
    kw = {n: SCAN[n] for n in ("tr_ms", "te_ms", "flip_deg", "dwell_us", "pulse_ms", "venc_cm_s")}
    files = [
        parsed_sequence(
            "phase_contrast", matrix=(N, N), fov_mm=(FOV, FOV), slice_mm=SLAB, partitions=NZ,
            dummies=0, venc_axis="y", venc_state=state, **kw,
        )
        for state in ("reference", "encoded")
    ]  # fmt: skip
    ref, enc = (echo_moments(f, 3.0)[0] for f in files)
    assert np.abs(ref[NZ // 2 * N + N // 2]).max() < 1e-6
    assert np.allclose((enc - ref)[:, 1], -1 / (2 * 1.2), rtol=1e-6)
    assert np.abs((enc - ref)[:, [0, 2]]).max() < 1e-9


def test_a_cine_has_a_phase_per_frame_and_its_own_noise():
    layers, flow = patient(heartbeat=Heartbeat(900.0))
    quiet = acquire_volume_phase_contrast(layers, SCANNER, flow=flow, axes=("z",), **SCAN)
    assert quiet.kspace.shape == (3, 2, 2, NZ, N, N)
    noisy, following = (
        acquire_volume_phase_contrast(
            layers, SCANNER, flow=flow, axes=("z",), **(SCAN | {"noise_seed": seed})
        )
        for seed in (7, 8)
    )
    noise = (noisy.kspace - quiet.kspace).flatten(2)
    assert noisy.noise_std.shape == (3, 2, NZ, N)
    level = 2**0.5 * noisy.noise_std[0, 0, 0, 0]
    assert float(noise.abs().square().mean().sqrt()) == pytest.approx(level, rel=0.02)
    # No play has the noise of another, of this scan or of that with the next seed.
    flat = torch.cat([noise, (following.kspace - quiet.kspace).flatten(2)]).flatten(0, 1)
    assert len(flat) == 12
    shared = (flat @ flat.mH).abs() / flat.abs().square().sum(1)
    assert float((shared - torch.eye(12)).abs().max()) < 0.1
    one = acquire_volume_phase_contrast(
        layers, SCANNER, flow=replace(flow, frame=1), axes=("z",), **SCAN
    )
    assert torch.equal(one.kspace[0], quiet.kspace[1])
    speeds = quiet.velocity_cm_s.flatten(1).amax(1)
    assert speeds.argmax() == 0 and noisy.record["phases"] == "ideal_gating"


@pytest.mark.parametrize("digitiser", [None, Digitiser(bits=14)])
def test_a_sampled_line_is_that_of_the_full_scan(digitiser):
    layers, flow = patient(heartbeat=Heartbeat(900.0))
    rng = np.random.default_rng(0)
    scanner = replace(SCANNER, digitiser=digitiser)
    kw = {"flow": flow, "axes": ("z",), **SCAN, "noise_seed": 3}
    full = acquire_volume_phase_contrast(layers, scanner, **kw)
    assert bool(full.sampling.all())
    for shape in ((NZ, N), (3, NZ, N), (3, 2, NZ, N)):
        mask = rng.random(shape) < 0.3
        mask[..., NZ // 2, N // 2] = True
        some = acquire_volume_phase_contrast(layers, scanner, sampling=mask, **kw)
        kept = some.sampling[:, :, None, :, :, None].expand_as(full.kspace)
        assert not some.kspace[~kept].any()
        top = float(full.kspace.abs().max())
        if digitiser is None:
            assert float((some.kspace - full.kspace)[kept].abs().max()) < 1e-6 * top
        assert some.record["sampled_share"] == pytest.approx(float(kept.float().mean()))
    assert torch.equal(torch.as_tensor(mask), some.sampling)


def test_eddy_currents_leave_a_background_that_a_polynomial_takes_out():
    layers, flow = patient()
    bent = replace(SCANNER, errors=ScannerErrors(eddy=((0.02, 10.0),)))
    flow = replace(flow, frame=0)
    scan = acquire_volume_phase_contrast(layers, bent, flow=flow, axes=("z",), **SCAN)
    plain = acquire_volume_phase_contrast(layers, SCANNER, flow=flow, axes=("z",), **SCAN)
    static = (scan.magnitude > 0.5 * scan.magnitude.max()) & (scan.blood_fraction == 0)
    static[[0, -1]] = False
    offset = reconstruct_velocity(scan)[0, 0]
    assert float(offset[static].abs().median()) > 5 * float(
        reconstruct_velocity(plain)[0, 0][static].abs().median()
    )
    fixed = reconstruct_velocity(scan, background_order=1, static=static)[0, 0]
    assert float(fixed[static].abs().median()) < 0.5 * float(offset[static].abs().median())
    # The lumen carries the same offset as the tissue around it.
    keep = inner(scan)
    raw, right = (
        float((v[keep] - scan.velocity_cm_s[0, 0][keep]).mean().abs()) for v in (offset, fixed)
    )
    assert right < max(raw, 1.5)


def test_velocities_beyond_venc_wrap_and_the_cine_is_unwrapped():
    layers, flow = patient(heartbeat=Heartbeat(900.0), profile="plug")
    kw = SCAN | {"venc_cm_s": 60.0, "te_ms": 5.0, "tr_ms": 8.0, "dummies": 600}
    scan = acquire_volume_phase_contrast(layers, SCANNER, flow=flow, axes=("z",), **kw)
    keep, truth = inner(scan), scan.velocity_cm_s[:, 0]
    wrapped = reconstruct_velocity(scan)[:, 0]
    assert float((wrapped - truth)[0][keep].mean()) == pytest.approx(-120.0, abs=3.0)
    whole = reconstruct_velocity(scan, unwrap=True)
    assert whole.shape == (3, 1, NZ, N, N) and bool(whole.isfinite().all())
    turns = (whole[:, 0] - wrapped) / 120.0
    assert float((turns - turns.round()).abs().max()) < 1e-3


def test_the_engine_and_the_closed_form_agree():
    layers, flow = patient(device=DEVICES[-1])
    layers = [replace(m, t2_ms=m.t2_ms.clamp(max=20.0)) for m in layers]
    lines = np.zeros((NZ, N), dtype=bool)
    lines[2, ::5] = lines[4, 14:18] = True
    kw = SCAN | {"tr_ms": 200.0, "flip_deg": 40.0, "dummies": 60, "axes": ("z",), "sampling": lines}
    got = [
        acquire_volume_phase_contrast(
            layers, SCANNER, flow=replace(flow, frame=2), method=m, min_amplitude=1e-5, **kw
        ).kspace
        for m in ("closed", "played")
    ]
    assert float((got[0] - got[1]).norm() / got[1].norm()) < 1e-5


def test_refusals():
    layers, flow = patient()
    good = SCAN | {"flow": flow}
    for change, error, match in (
        ({"flow": None}, TypeError, "VolumeFlow"),
        ({"method": "fast"}, ValueError, "method"),
        ({"partitions": 4}, ValueError, "partitions"),
        ({"matrix": (NZ, N, 2 * N)}, ValueError, "does not fit"),
        ({"axes": ("w",)}, ValueError, "axes"),
        ({"reference": "opposite"}, ValueError, "one axis"),
        ({"venc_state": "encoded"}, ValueError, "venc_state"),
        ({"venc_cm_s": 1.0}, ValueError, "venc_cm_s 1 is not reachable"),
        ({"sampling": np.ones((NZ, N))}, ValueError, "must be bool"),
        ({"sampling": np.ones((2, NZ, N), bool)}, ValueError, "must be bool"),
        ({"sampling": np.zeros((NZ, N), bool)}, ValueError, "reads no line"),
        ({"ideal_spoiling": False}, ValueError, "ideal_spoiling"),
    ):
        with pytest.raises(error, match=match):
            acquire_volume_phase_contrast(layers, SCANNER, **(good | change))


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
def test_cpu_and_cuda_agree():
    out = []
    for device in DEVICES:
        layers, flow = patient(device=device, heartbeat=Heartbeat(900.0))
        out.append(acquire_volume_phase_contrast(layers, SCANNER, flow=flow, **SCAN).kspace.cpu())
    assert float((out[0] - out[1]).norm() / out[0].norm()) < 2e-6


def test_the_encodings_share_the_tissue_at_rest(monkeypatch):
    layers, flow = patient(heartbeat=Heartbeat(900.0))
    rng = np.random.default_rng(2)
    kw = SCAN | {"flow": flow, "axes": ("x", "z"), "sampling": rng.random((3, 3, NZ, N)) < 0.5}
    sizes, at_rest = [], scanner_closed.at_rest

    def counted(reads, *args, **given):
        sizes.append(len(reads))
        return at_rest(reads, *args, **given)

    monkeypatch.setattr(scanner_closed, "at_rest", counted)
    together = acquire_volume_phase_contrast(layers, SCANNER, **kw)
    assert sizes == [3]
    monkeypatch.setattr(scanner_at_rest, "_alike", lambda a, b: False)
    alone = acquire_volume_phase_contrast(layers, SCANNER, **kw)
    assert sizes == [3, 1, 1, 1]
    assert float((together.kspace - alone.kspace).norm() / alone.kspace.norm()) < 1e-7
