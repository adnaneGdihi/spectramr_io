"""The CSF of a slab is that of its slices, the fourth ventricle passes what the aqueduct gives it, and breathing adds the
measured share."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.csf_flow import CsfPulse, csf_velocity
from spectramr_io.csf_slab import CsfBreath, add_fourth_ventricle, csf_slab
from spectramr_io.patient_volume import render_volume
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
    with pytest.raises(ValueError, match="at least one"):
        csf_slab([])
    assert replace(CsfPulse(), aqueduct_ul=1.0) != CsfPulse()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_gives_the_slab_of_the_cpu():
    a, b = (csf_slab(layers(0, 2, d), frames=4) for d in ("cpu", "cuda"))
    assert b.cells.device.type == "cuda" and torch.equal(a.cells, b.cells.cpu())
    assert torch.allclose(a.unit, b.unit.cpu(), atol=1e-4)
