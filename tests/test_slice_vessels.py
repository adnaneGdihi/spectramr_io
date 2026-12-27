"""The middle cerebral arteries of one slice drawn along their path: footprint, speeds, the pulses
their blood has seen, and the velocity a phase contrast decodes in them."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io import vessel_flow as vf
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.phase_contrast import acquire_phase_contrast, reconstruct_velocity
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.volume_flow import mz_after

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])
SCANNER = ScannerCondition(3.0, 1, coil_seed=None)
MIDDLE = ("middle_cerebral_left", "middle_cerebral_right")


def brain(matrix=96, device="cpu", footprint="path", **kw):
    spec = pt.PatientSpec("brain", "healthy", 1, tissue_cv=0.0)
    maps = pt.render_patient(spec, matrix=matrix, fov_mm=220.0, field_t=3.0, device=device)
    maps = vf.add_cerebral_vessels(maps, footprint=footprint)
    return replace(maps, flow=vf.vessel_velocity(maps, frames=8, **kw))


def test_the_footprint_is_the_path_and_the_others_stay_discs():
    disc, path = brain(footprint="disc"), brain()
    assert disc.record["cerebral_vessels_footprint"] == "disc"
    assert path.record["cerebral_vessels_footprint"] == "path"
    assert "vessel_paths" not in disc.record and disc.flow.along is None
    assert set(path.record["vessel_paths"]) == set(MIDDLE)
    y, x = vf._positions(path)
    code = path.label_names.index("blood")
    lumen, round_ = (m.labels == code for m in (path, disc))
    ax = path.record["pial_semi_axes_mm"][0]
    band = lumen & ((y + 7.0).abs() <= 2.5) & (x.abs() > 0.2 * ax - 2.5)
    apart = x.abs() < 0.2 * ax - 2.5
    assert torch.equal(lumen & apart, round_ & apart), "the vessels through the slice"
    assert bool((lumen & ~apart).any()) and torch.equal(band, lumen & ~apart)
    straight = ((y + 7.0).abs() < 2.4) & (x.abs() > 0.32 * ax) & (x.abs() < 0.68 * ax + 2.4)
    assert bool(lumen[straight].all()), "lumen from the bend to the end"
    assert float(x[lumen & ~apart].abs().max()) < 0.68 * ax + 2.5
    # The mask, the speeds and the history have the same cells; blood keeps its maps everywhere.
    moving = (path.flow.velocity_cm_s != 0).any(0).any(0)
    assert torch.equal(moving & ~apart, lumen & ~apart)
    cells = torch.zeros_like(lumen).view(-1)
    cells[path.flow.along.cells] = True
    assert torch.equal(cells.view_as(lumen), lumen & ~apart)
    assert len(torch.unique(path.t1_ms[lumen])) == 1


def test_the_speed_is_that_of_the_table_on_the_axis_of_the_path():
    path = brain()
    y, x = vf._positions(path)
    ax = path.record["pial_semi_axes_mm"][0]
    straight = (x.abs() > 0.34 * ax) & (x.abs() < 0.67 * ax) & ((y + 7.0).abs() < 2.4)
    for i in range(8):
        axis = vf.waveform(vf.VESSELS[MIDDLE[0]], (i + 0.5) / 8)
        want = axis * (1 - ((y + 7.0) / 2.5) ** 2) * torch.sign(x)
        got = path.flow.velocity_cm_s[i]
        assert torch.allclose(got[0][straight].double(), want[straight], atol=0.02 * axis)
        assert float(got[1:, straight].abs().max()) < 0.02 * axis
    bend = (path.flow.velocity_cm_s[1, 2] > 0) & (x.abs() > 0.2 * ax - 2.5)
    assert bool(bend.any()), "the blood rises into the slice"


def test_the_way_of_the_blood_in_the_slice():
    """On the axis: the arc from the lower face of the slice, then straight on."""
    path = brain()
    along, (y, x) = path.flow.along, vf._positions(path)
    ax = path.record["pial_semi_axes_mm"][0]
    x, off = x.flatten()[along.cells].abs(), y.flatten()[along.cells] + 7.0
    bend = 0.12 * ax
    arc = bend * (math.pi / 2 - math.asin(1 - 2.5 / bend))
    some = x > 0.34 * ax
    # In units of the axis' displacement slow blood took longer.
    want = (arc + x - 0.32 * ax) / (1 - (off / 2.5) ** 2)
    way = along.travel_mm.mean(0)
    assert int(some.sum()) > 50
    assert float((way / want - 1)[some & (off.abs() < 1.0)].abs().max()) < 0.03
    thick = vf.vessel_velocity(replace(path, slice_mm=8.0, flow=None), frames=8).along
    assert bool((thick.travel_mm.mean(0) > way)[some].all()), (
        "a thicker slice holds more of the way"
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("beat", [False, True])
def test_its_blood_has_seen_the_pulses_of_its_way(beat, device):
    """Without velocity phase the flow is the object at rest with its blood brighter by the mean
    over each cell of the magnetisation after the pulses since it came in."""
    maps = brain(matrix=64, device=device, heartbeat=Heartbeat(900.0) if beat else None)
    seq = parsed_sequence(
        "gradient_echo", matrix=(64, 64), fov_mm=(220.0, 220.0), slice_mm=5.0, tr_ms=20.0, te_ms=5.0,
        flip_deg=20.0, dummies=60,
    )  # fmt: skip
    flow = replace(maps.flow, heartbeat=None, frame=1, velocity_phase=False)
    along, tr = flow.along, 0.02
    t1 = float(maps.t1_ms.flatten()[along.cells[0]]) * 1e-3
    kw = {"flip_rad": math.radians(20.0), "tr_s": tr, "t1_s": t1}
    moved = along.moved_mm(1, tr, 400)
    near, far = along.travel_mm.cpu().numpy()
    ways = near + (np.arange(400)[:, None] + 0.5) / 400 * (far - near)
    seen = np.stack([
        np.searchsorted(moved[v], w, side="right") - 1
        for v, w in zip(along.vessel.tolist(), ways.T, strict=True)
    ])  # fmt: skip
    ratio = mz_after(seen, **kw).mean(1) / mz_after(10**6, **kw)
    assert ratio.max() > 2.0 > 1.3 > ratio.min()
    others = maps.flow.velocity_cm_s.clone()
    others.flatten(2)[:, :, along.cells] = 0.0
    pd = maps.pd.clone()
    pd.view(-1)[along.cells] *= torch.as_tensor(ratio, dtype=pd.dtype, device=pd.device)
    play_ = lambda m: play(seq, m, SCANNER, matrix=(64, 64), noise_seed=None).signal  # noqa: E731
    got = play_(replace(maps, flow=flow))
    want = play_(replace(maps, pd=pd, flow=replace(flow, velocity_cm_s=others, along=None)))
    still = play_(replace(maps, flow=replace(flow, velocity_cm_s=others, along=None)))
    assert float((got - want).norm()) < 5e-3 * float((got - still).norm())


@pytest.mark.parametrize("device", DEVICES)
def test_the_velocity_decodes_along_the_artery(device):
    """What the shift along the readout takes from a voxel, blood from upstream brings back."""
    errors = {}
    for footprint in ("disc", "path"):
        maps = brain(device=device, footprint=footprint)
        maps = replace(maps, flow=replace(maps.flow, frame=1))
        scan = acquire_phase_contrast(
            maps, SCANNER, matrix=(96, 96), venc_cm_s=150.0, tr_ms=20.0, te_ms=5.0, flip_deg=20.0,
            noise_seed=None, axes=("x",), min_amplitude=1e-3, dummies=60,
        )  # fmt: skip
        truth, share = scan.velocity_cm_s[0, 0], scan.blood_fraction
        lying = (share > 0.99) & (truth.abs() > 1.0)
        if footprint == "path":  # three voxels at the bend: slow blood, and none from outside
            lying &= (torch.arange(96, device=device) - 48).abs() >= 10
        assert int(lying.sum()) >= 2
        error = (reconstruct_velocity(scan)[0, 0] - truth)[lying]
        errors[footprint] = float(error.square().mean().sqrt())
    assert errors["path"] < 9.0 < 60.0 < errors["disc"]


def test_a_jet_and_the_refusals():
    maps = brain()
    jet = vf.vessel_velocity(maps, frames=8, jet=vf.Jet(MIDDLE[0], 0.4))
    assert float(jet.velocity_cm_s.max()) == pytest.approx(
        float(maps.flow.velocity_cm_s[:, 0].max()) / 0.36, rel=0.1
    )
    with pytest.raises(ValueError, match="peak_cm_s"):
        vf.vessel_velocity(maps, jet=vf.Jet(MIDDLE[0], 0.4, peak_cm_s=200.0))
    with pytest.raises(ValueError, match="direction is fixed"):
        vf.vessel_velocity(maps, speeds={MIDDLE[0]: vf.Vessel(80.0, 35.0, (0, 0, 1))})
    with pytest.raises(ValueError, match="footprint 'tube'"):
        vf.add_cerebral_vessels(maps, footprint="tube")
    with pytest.raises(ValueError, match="along must be a VolumeFlow"):
        replace(maps.flow, velocity_cm_s=maps.flow.velocity_cm_s[:2])
    seq = parsed_sequence(
        "balanced_ssfp", matrix=(32, 32), fov_mm=(220.0, 220.0), slice_mm=5.0, tr_ms=6.0,
        flip_deg=40.0, dummies=4,
    )  # fmt: skip
    with pytest.raises(ValueError, match="balanced sequence"):
        play(seq, brain(matrix=32), SCANNER, matrix=(32, 32), noise_seed=None)
