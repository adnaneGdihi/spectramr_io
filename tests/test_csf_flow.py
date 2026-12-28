"""The CSF of a beat: the volume that passes each way is the stroke volume, nothing is gained, and phase contrast
reads the velocities back."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.csf_flow import AQUEDUCT_MM, CsfPulse, add_aqueduct, csf_velocity
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.patient_volume import render_volume
from spectramr_io.phase_contrast import acquire_phase_contrast, reconstruct_velocity
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.tissue_maps import slab
from spectramr_io.tissue_ops import tissue_mask
from spectramr_io.vessel_flow import add_cerebral_vessels, vessel_velocity

NEEDS = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
SPEC = pt.PatientSpec("brain", "healthy", 3)


def at_height(z_mm, matrix=256, device="cpu", fov=224.0):
    """The slice at ``z_mm`` (a multiple of 2)."""
    return render_volume(SPEC, matrix=matrix, fov_mm=fov, slices=1, slice_mm=2.0,
                         offset=round(z_mm / 2), field_t=3.0, device=device)[0]  # fmt: skip


def volumes(maps, flow, cells, beat_s):
    """``(up, down)`` in mm^3 through ``cells`` over a beat."""
    area = (maps.fov_mm[0] / maps.pd.shape[0]) * (maps.fov_mm[1] / maps.pd.shape[1])
    rate = flow.velocity_cm_s[:, 2][:, cells].double().sum(1) * 10 * area
    step = beat_s / flow.frames
    return float(rate.clamp_min(0).sum()) * step, float(-rate.clamp_max(0).sum()) * step


@pytest.mark.parametrize("profile", ["laminar", "plug"])
def test_the_stroke_volumes_pass_and_nothing_is_gained(profile):
    maps = add_aqueduct(at_height(-20.0))
    flow = csf_velocity(maps, frames=64, profile=profile)
    tube = flow.velocity_cm_s[:, 2].abs().amax(0) > 0
    tube &= tissue_mask(maps, "ventricle")
    up, down = volumes(maps, flow, tube, 0.87)
    assert up == pytest.approx(43.0, rel=2e-3) and down == pytest.approx(43.0, rel=2e-3)
    outside = tissue_mask(maps, "csf")
    top = maps.record["pial_semi_axes_mm"][2]
    want = 615.0 * (top + 20.0) / (top + 75.0)
    assert volumes(maps, flow, outside, 0.87) == pytest.approx((want, want), rel=3e-3)
    # The measured mean speeds of the aqueduct are 5.0 up and 5.6 down.
    mean = flow.velocity_cm_s[:, 2][:, tube].mean(1)
    assert 4.0 < float(mean.max()) < 6.5
    ratio = float(flow.velocity_cm_s[:, 2][:, tube].max() / mean.max())
    assert (1.7 < ratio <= 2.0) if profile == "laminar" else ratio == pytest.approx(1.0, abs=1e-5)
    assert not flow.velocity_cm_s[:, :2].any()
    tissue = tissue_mask(maps, "white_matter", "cerebellum_brainstem", "cortical_grey", "fat")
    assert not flow.velocity_cm_s[:, 2][:, tissue].any()


def test_the_phases_and_a_net_flow():
    maps = add_aqueduct(at_height(-20.0))
    flow = csf_velocity(maps, frames=360, pulse=CsfPulse(net_ml_min=-0.47), profile="plug")
    v = flow.velocity_cm_s[:, 2]
    tube = v[:, tissue_mask(maps, "ventricle")][:, 0]
    lowest = lambda x: float(x.argmin()) + 0.5  # noqa: E731
    assert lowest(tube) == pytest.approx(360 * 0.175 + 52.5, abs=1.0)
    outside = v[:, tissue_mask(maps, "csf")][:, 0]
    assert lowest(outside) == pytest.approx(360 * 0.175 + 22.1, abs=1.0)
    area = flow.record["csf"]["aqueduct"]["area_mm2"]
    assert float(tube.double().mean()) * 10 * area * 60e-3 == pytest.approx(-0.47, rel=1e-4)
    assert abs(float(outside.double().mean())) < 1e-6


def test_the_ventricles_move_less_with_height():
    # Without an aqueduct and at the reference height the ventricles have their share.
    peaks = []
    for z in (-10.0, 0.0, 10.0):
        got = csf_velocity(at_height(z, matrix=64)).record["csf"]["ventricle"]
        peaks.append(got["stroke_ul"])
    above = pt.render_patient(SPEC, matrix=64, fov_mm=224.0, field_t=3.0, slice_index=2)
    assert csf_velocity(above).record["csf_z_mm"] == 10.0
    assert 43.0 > peaks[0] > peaks[1] > peaks[2] > 0


def test_phase_contrast_reads_the_velocity_back():
    """A column of CSF alone, at rest in the plane, against the field it was given, in every phase."""
    n = 32
    maps = pt.render_patient(SPEC, matrix=n, fov_mm=224.0, field_t=3.0)
    y, x = torch.meshgrid(torch.arange(2 * n), torch.arange(2 * n), indexing="ij")
    inside = (y - n) ** 2 + (x - n) ** 2 <= 100
    code = maps.label_names.index("csf")
    other = maps.label_names.index("white_matter")
    maps = replace(
        maps, labels=torch.where(inside, code, other).to(torch.uint8), pd=inside.float(),
        t1_ms=torch.full_like(maps.pd, 4000.0), t2_ms=torch.full_like(maps.pd, 1000.0),
        ppm=torch.zeros_like(maps.pd),
    )  # fmt: skip
    beat = Heartbeat(900.0)
    flow = csf_velocity(
        maps, frames=4, heartbeat=beat, pulse=CsfPulse(subarachnoid_ul=2e5), inflow=False
    )
    maps = replace(maps, flow=flow)
    kw: Any = {"matrix": (n, n), "tr_ms": 25.0, "te_ms": 8.0, "flip_deg": 10.0, "dummies": 100}
    peak = flow.record["csf"]["subarachnoid"]["peak_cm_s"]
    seen = acquire_phase_contrast(
        maps, ScannerCondition(3.0, 1, coil_seed=1), venc_cm_s=2 * peak, noise_seed=None, **kw
    )
    got = reconstruct_velocity(seen)[:, 0, n // 2, n // 2]
    want = flow.velocity_cm_s[:, 2, n, n]
    assert float(want.max()) > 0 > float(want.min())
    torch.testing.assert_close(got, want, rtol=0, atol=0.005 * peak)


def test_with_the_blood_of_the_vessels():
    maps = add_cerebral_vessels(at_height(0.0, matrix=64))
    blood = vessel_velocity(maps, frames=8)
    both = csf_velocity(maps, blood=blood)
    fluid = tissue_mask(maps, "csf", "ventricle")
    assert torch.equal(both.velocity_cm_s[..., ~fluid], blood.velocity_cm_s[..., ~fluid])
    assert not blood.velocity_cm_s[..., fluid].any() and both.velocity_cm_s[:, 2][:, fluid].any()
    assert both.frames == 8 and {"vessels", "csf"} <= set(both.record)
    # Without a call nothing of a patient moves.
    assert maps.flow is None


def test_refusals():
    maps = at_height(0.0, matrix=64)
    with pytest.raises(ValueError, match=r"runs from -32 to -12 mm"):
        add_aqueduct(maps)
    low = at_height(-20.0, matrix=64)
    with pytest.raises(ValueError, match="raise matrix"):
        add_aqueduct(low)
    with pytest.raises(ValueError, match="one slice"):
        csf_velocity(slab([maps, maps]))
    with pytest.raises(ValueError, match="needs a brain"):
        csf_velocity(
            pt.render_patient(
                pt.PatientSpec("knee", "healthy", 1), matrix=32, fov_mm=84, field_t=3.0
            )
        )
    with pytest.raises(ValueError, match="profile"):
        csf_velocity(maps, profile="blunt")
    with pytest.raises(ValueError, match="frames"):
        csf_velocity(maps, frames=1)
    with pytest.raises(ValueError, match="aqueduct_ul"):
        CsfPulse(aqueduct_ul=-1.0)
    with pytest.raises(ValueError, match="own heartbeat"):
        csf_velocity(maps, blood=csf_velocity(maps), heartbeat=Heartbeat(900.0))
    assert AQUEDUCT_MM[0] < AQUEDUCT_MM[1] and math.isfinite(sum(AQUEDUCT_MM))


@NEEDS
def test_cuda_matches_the_cpu():
    a, b = (add_aqueduct(at_height(-20.0, device=d)) for d in ("cpu", "cuda"))
    assert torch.equal(a.labels, b.labels.cpu())
    x, y = csf_velocity(a).velocity_cm_s, csf_velocity(b).velocity_cm_s
    torch.testing.assert_close(x, y.cpu(), rtol=1e-4, atol=1e-5)


@NEEDS
def test_phase_contrast_shows_the_aqueduct():
    """0.6 mm voxels: the flow through the aqueduct from the measured velocities and areas."""
    n, fov = 256, 153.6
    maps = add_aqueduct(at_height(-20.0, matrix=n, device="cuda", fov=fov))
    flow = csf_velocity(maps, frames=8, heartbeat=Heartbeat(870.0), profile="plug", inflow=False)
    maps = replace(maps, flow=flow)
    seen = acquire_phase_contrast(
        maps, ScannerCondition(3.0, 1, coil_seed=1), matrix=(n, n), venc_cm_s=12.0, tr_ms=30.0, te_ms=12.0,
        flip_deg=10.0, dummies=50, noise_seed=None,
    )  # fmt: skip
    middle = maps.record["aqueduct"]["centre_mm"][1] / (fov / n) + n // 2
    here = (slice(None), 0, round(middle), n // 2)
    got, want = reconstruct_velocity(seen)[here].cpu(), seen.velocity_cm_s[here].cpu()
    assert float(want.max()) > 4.0 > -4.0 > float(want.min())
    # The disc is three voxels wide, so its middle voxel still sees some of the tissue around it.
    torch.testing.assert_close(got, want, rtol=0, atol=0.2 * float(want.max()))
