"""The CSF of a slab is that of its slices, the fourth ventricle passes what the aqueduct gives it, and breathing adds the
measured share."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.csf_flow import csf_velocity
from spectramr_io.csf_slab import CsfBreath, add_fourth_ventricle, csf_slab
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.patient_volume import render_volume
from spectramr_io.phase_contrast import reconstruct_velocity
from spectramr_io.phase_contrast_volume import acquire_volume_phase_contrast
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.tissue_ops import tissue_mask

SPEC = pt.PatientSpec("brain", "healthy", 3)


def layers(low_mm, count, device="cpu", matrix=96):
    return render_volume(SPEC, matrix=matrix, fov_mm=224.0, slices=count, slice_mm=4.0,
                         offset=low_mm / 4, field_t=3.0, device=device)  # fmt: skip


def test_a_slab_has_the_speeds_of_its_slices():
    some = layers(0, 3)
    flow = csf_slab(some, frames=8)
    assert flow.frames == 8 and not flow.unit[:2].any()
    for frame in (0, 5):
        got = torch.zeros(flow.shape, dtype=torch.float64).flatten()
        wave = torch.as_tensor(flow.waves_cm_s)[flow.vessel, frame]
        got[flow.cells] = flow.unit[2].double() * wave
        want = torch.stack([csf_velocity(m, frames=8).velocity_cm_s[frame, 2] for m in some])
        assert want.abs().max() > 0
        assert torch.allclose(got.view(flow.shape), want.double(), atol=1e-6)


def test_the_fourth_ventricle_passes_the_volume_of_the_aqueduct_and_lets_it_out():
    drawn = [add_fourth_ventricle(m) for m in layers(-46, 1) + layers(-38, 1)]
    volumes = [csf_velocity(m).record["csf"]["ventricle"]["stroke_ul"] for m in drawn]
    heights = [m.record["volume"]["z_mm"] for m in drawn]
    assert volumes == pytest.approx([43 * (z + 58) / 26 for z in heights])
    assert int(tissue_mask(drawn[0], "ventricle").sum()) > 0
    with pytest.raises(ValueError, match="this slice is at"):
        add_fourth_ventricle(layers(0, 1)[0])


@pytest.mark.parametrize("seed", [0, 3, 11, 19])
def test_the_fourth_ventricle_is_drawn_whole_at_every_height_it_claims(seed):
    stack = render_volume(pt.PatientSpec("brain", "healthy", seed), matrix=192, fov_mm=224.0, slices=25,
                          slice_mm=1.0, offset=-45, field_t=3.0)  # fmt: skip
    for maps in stack:
        z = maps.record["volume"]["z_mm"]
        got = float(tissue_mask(add_fourth_ventricle(maps), "ventricle").sum()) * (224 / 384) ** 2
        want = math.pi * 7.5 * 4.5 * (1 - ((z + 45) / 13) ** 2)
        # Near its ends it is a few cells large.
        assert got == pytest.approx(want, rel=0.12, abs=8.0), z


def test_breathing_adds_the_measured_share_and_none_changes_nothing():
    maps = layers(0, 1)[0]
    plain, still = csf_velocity(maps), csf_velocity(maps, breath=CsfBreath(phase=0.0))
    assert torch.equal(plain.velocity_cm_s, still.velocity_cm_s)
    deep = csf_velocity(maps, breath=CsfBreath(phase=0.25))
    more = (deep.velocity_cm_s - plain.velocity_cm_s)[:, 2]
    for name, share in (("ventricle", 0.230 / 0.435), ("csf", 0.732 / 1.924)):
        part = {"csf": "subarachnoid"}.get(name, name)
        peak = plain.record["csf"][part]["peak_cm_s"]
        assert float(more[:, tissue_mask(maps, name)].mean()) == pytest.approx(
            share * peak, rel=1e-3
        )
    assert "breath" not in plain.record
    with pytest.raises(ValueError, match="phase"):
        CsfBreath(phase=2.0)
    with pytest.raises(ValueError, match="neck"):
        CsfBreath(neck=math.inf)


def test_refusals_of_a_slab():
    some = layers(0, 1)
    with pytest.raises(ValueError, match="profile"):
        csf_slab(some, profile="round")
    with pytest.raises(ValueError, match="no layers"):
        csf_slab([])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_gives_the_slab_of_the_cpu():
    a, b = (csf_slab(layers(0, 2, d), frames=4) for d in ("cpu", "cuda"))
    assert b.cells.device.type == "cuda" and torch.equal(a.cells, b.cells.cpu())
    assert torch.allclose(a.unit, b.unit.cpu(), atol=1e-4)


def _scan(some, flow, method, dummies):
    """The measured speed ``(frame, z, y, x)`` in cm/s, and the scan."""
    n = some[0].pd.shape[-1] // some[0].oversample
    size = (len(some), n, n)
    scan = acquire_volume_phase_contrast(
        some, ScannerCondition(field_t=3.0, coil_seed=1), flow=flow, matrix=size, slab_mm=4.0 * len(some),
        venc_cm_s=1.0, noise_seed=None, axes=("z",), method=method, tr_ms=40.0, te_ms=16.0, flip_deg=15.0, dummies=dummies,
    )  # fmt: skip
    return reconstruct_velocity(scan)[:, 0], scan


def _image_of(some, flow, n):
    """The speed that the image of ``n`` shows by a sum over cells: steady signal, phase of the motion, Fourier cut-off."""
    t1, t2, pd = (
        torch.stack([getattr(m, k) for m in some]).double() for k in ("t1_ms", "t2_ms", "pd")
    )
    e1, a = torch.exp(-40.0 / t1.clamp_min(1)), math.radians(15.0)
    signal = pd * (1 - e1) / (1 - e1 * math.cos(a)) * torch.exp(-16.0 / t2.clamp_min(1))
    cells = signal.shape[-1]
    place = (torch.arange(cells, dtype=torch.float64) + 0.5) / (cells // n) - 0.5
    k = torch.arange(-(n // 2), n // 2, dtype=torch.float64) / n
    image = torch.exp(2j * math.pi * torch.arange(n)[:, None] * k) @ torch.exp(
        -2j * math.pi * k[:, None] * place
    )
    seen = []
    for frame in range(flow.frames):
        speed = torch.zeros(signal.numel(), dtype=torch.float64)
        speed[flow.cells] = (
            flow.unit[2].double() * torch.tensor(flow.waves_cm_s)[flow.vessel, frame]
        )
        still, moved = (image @ (signal * torch.exp(1j * math.pi * w * speed.view_as(signal))) @ image.mT for w in (0, 1))  # fmt: skip
        seen.append(torch.angle(moved * still.conj()) / math.pi)
    return torch.stack(seen)


def _share(got, want, where):
    a, b = got[:, where].double(), want[:, where].double()
    return float((a * b).sum() / b.square().sum())


def test_a_scan_of_the_slab_measures_its_speeds():
    some = layers(0, 4, matrix=32)
    flow = csf_slab(some, frames=4, heartbeat=Heartbeat(870.0))
    got, scan = _scan(some, flow, "closed", 400)
    fluid = scan.blood_fraction > 0.95
    assert int(fluid.sum()) > 20
    assert _share(got, _image_of(some, flow, 32), fluid) == pytest.approx(1.0, abs=0.06)


def test_a_played_scan_adds_the_same_motion_to_the_fluid_at_rest():
    """The rest of the transverse magnetisation of the fluid leaves an offset, which a scan without velocity has too."""
    some = layers(0, 2, matrix=32)
    flow = csf_slab(some, frames=2, heartbeat=Heartbeat(870.0))
    got, scan = _scan(some, flow, "played", 20)
    rest, _ = _scan(some, replace(flow, velocity_phase=False), "played", 20)
    fluid = scan.blood_fraction > 0.95
    assert int(fluid.sum()) > 10
    assert _share(got - rest, _image_of(some, flow, 32), fluid) == pytest.approx(1.0, abs=0.1)


def test_a_scan_refuses_a_flow_that_moves_other_tissue():
    some = layers(0, 4, matrix=32)
    flow = csf_slab(some, frames=2)
    white = tissue_mask(some[0], "white_matter").flatten().nonzero()[:, 0]
    cells = flow.cells.clone()
    cells[0] = white[0]
    with pytest.raises(ValueError, match="not csf or ventricle"):
        _scan(some, replace(flow, cells=cells), "closed", 400)
    with pytest.raises(ValueError, match="not blood"):
        _scan(some, replace(flow, record={}), "closed", 400)
