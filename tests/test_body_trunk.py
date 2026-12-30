"""The trunk of a connected body: ribs, lungs, liver, stomach, spleen and bowel go on where chest and abdomen meet, and either sex has a pelvis."""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scipy import ndimage
from spectramr_io import _native
from spectramr_io import aorta_anatomy as aa
from spectramr_io import patient_twin as pt
from spectramr_io.body_chest import trunk_layers
from spectramr_io.connected_body import INSTEAD, STATIONS, Body, render_body
from spectramr_io.vessel_volume import vessel_flow

JOINT = next(s for s in STATIONS if s.anatomy == "thorax").low_mm
PELVIS = next(s for s in STATIONS if s.anatomy == "abdomen").low_mm
CELL, N = 2.0, 240
X, Y = np.meshgrid(*[(np.arange(N) - 0.5) * CELL - 240.0 + CELL / 2] * 2)
ORGANS = {
    "ribs": ("bone", "marrow", "cartilage"),
    "lung": ("lung",),
    "liver": ("liver",),
    "spleen": ("spleen",),
    "gut": ("bowel", "gas"),
    "blood": ("blood",),
}


@cache
def axial(seed, z, breath, *parts):
    body = Body(seed, tuple(pt.PatientSpec(p, "healthy", seed) for p in parts))
    return render_body(
        body, matrix=N, fov_mm=480, field_t=3.0, plane="axial", centre_mm=(0.0, 0.0, z), oversample=1, phase=(breath, 0.0)
    )[0]  # fmt: skip


def held(maps, organ):
    """The cells of ``organ`` with what lies in it, and without the spine."""
    code = [maps.label_names.index(n) for n in ORGANS[organ]]
    on = np.isin(maps.labels.numpy(), code)
    return on & ~((abs(X) < 48) & (Y > 20)) if organ == "ribs" else ndimage.binary_fill_holes(on)


def step_mm(p, q):
    """The mean distance between the outlines of ``p`` and ``q``, from each to the other."""
    p, q = (v & ~ndimage.binary_erosion(v) for v in (p, q))
    far = [ndimage.distance_transform_edt(~v)[w] for v, w in ((q, p), (p, q))]
    return float(np.concatenate(far).mean()) * CELL


@pytest.mark.parametrize("breath", [0.0, 1.0])
def test_no_organ_steps_where_chest_and_abdomen_meet(breath):
    for seed in range(1, 7):
        low, high = (axial(seed, JOINT + d, breath) for d in (-0.01, 0.01))
        for organ in ("liver", "spleen", "gut"):  # 14, 8 and 23 mm when each side drew its own
            assert step_mm(held(low, organ), held(high, organ)) < 2.5, (seed, organ)
        for organ in ("ribs", "lung"):  # they end above it
            assert max(held(m, organ).sum() for m in (low, high)) * CELL**2 < 40.0, (seed, organ)


@pytest.mark.parametrize("breath", [0.0, 1.0])
@pytest.mark.parametrize("sex", [(), ("female_pelvis",)], ids=["man", "woman"])
def test_no_organ_steps_where_abdomen_and_pelvis_meet(sex, breath):
    for seed in range(1, 4):
        low, high = (axial(seed, PELVIS + d, breath, *sex) for d in (-0.01, 0.01))
        # 17, 29 and 21 mm when each side drew its own; the bones are the ilia here
        for organ, most in (("gut", 6.0), ("ribs", 3.0), ("blood", 7.0)):
            assert step_mm(held(low, organ), held(high, organ)) < most, (seed, organ)


@pytest.mark.parametrize("anatomy", ["abdomen", "prostate"])
def test_a_part_of_a_body_is_drawn_as_far_as_a_true_shape(anatomy):
    how: dict[str, Any] = {"matrix": 64, "fov_mm": 400, "field_t": 3.0, "slice_index": 5}
    (part, solid) = (
        pt.render_patient(pt.PatientSpec(anatomy, "healthy", 1, details=d), **how)
        for d in (("joined",), ("true_shape", "joined"))
    )
    assert (
        torch.equal(part.labels, solid.labels) and part.record["details"] == solid.record["details"]
    )


def test_the_stations_lie_where_the_scenes_are_drawn_for():
    prostate, uterus, chest = _native.patient_body_heights()
    at = {s.anatomy: s for s in (*STATIONS, *(s for _, s in INSTEAD.values()))}
    assert at["abdomen"].at_mm - at["prostate"].at_mm == prostate
    assert at["female_pelvis"].at_mm - at["prostate"].at_mm == uterus
    assert at["thorax"].low_mm == chest


def test_the_organs_have_the_volumes_of_an_adult():
    """The liver of a body goes up into the dome of the chest; ranges as in ``_validation``, for the liver up to the larger ones of men."""
    layers = render_body(
        Body(2), matrix=128, fov_mm=448, field_t=3.0, plane="axial", centre_mm=(0.0, 0.0, 120.0), slices=110, slice_mm=4.0, oversample=1
    )  # fmt: skip
    seen = np.stack([m.labels.numpy() for m in layers])
    for organ, low, high in (("liver", 1100, 2300), ("spleen", 90, 260), ("lung", 2200, 5500)):
        ml = (seen == layers[0].label_names.index(organ)).sum() * 3.5**2 * 4.0e-3
        assert low < ml < high, (organ, ml)


def test_the_diaphragm_parts_lung_and_belly():
    """No organ of the abdomen lies above it, and the stomach and the liver reach it."""
    (cut,) = render_body(
        Body(3), matrix=(240, 200), fov_mm=(240, 400), field_t=3.0, plane="coronal", centre_mm=(0.0, 0.0, 80.0), oversample=1
    )  # fmt: skip
    a, code = cut.labels.numpy(), cut.label_names.index
    air = np.isin(a, [code("lung")])
    organ = np.isin(a, [code(n) for n in ("liver", "spleen", "bowel", "fluid", "renal_cortex")])
    for col in np.flatnonzero(air.any(0) & organ.any(0)):
        assert np.flatnonzero(air[:, col]).max() < np.flatnonzero(organ[:, col]).min(), col
    top = np.array(
        [np.flatnonzero(organ[:, c]).min() if organ[:, c].any() else 240 for c in range(200)]
    )
    assert top[:90].min() < 75 and top[110:160].min() < 95


def test_a_lesion_of_the_liver_shows_above_the_joint():
    sick = Body(2, (pt.PatientSpec("abdomen", "liver_metastases", 2, severity=1.0),))
    how: dict[str, Any] = {"matrix": 128, "fov_mm": 448, "field_t": 3.0, "plane": "axial", "slices": 14, "slice_mm": 6.0, "oversample": 1}  # fmt: skip
    layers = render_body(sick, centre_mm=(0.0, 0.0, 85.0), **how)
    lesion = torch.stack([m.lesion for m in layers]) > 0
    marks = torch.stack([m.labels for m in layers])[lesion]
    assert int(lesion.sum()) > 20 and set(marks.tolist()) == {
        layers[0].label_names.index("liver_metastasis")
    }
    assert "abdomen" in layers[0].record["stations"]


def test_a_woman_has_a_womb_and_no_prostate():
    maps = render_body(
        Body(3, (pt.PatientSpec("female_pelvis", "fibroid", 3, severity=0.6),)),
        matrix=(160, 160), fov_mm=(320, 320), field_t=3.0, plane="sagittal", centre_mm=(0.0, 0.0, -150.0), slices=9, slice_mm=8.0,
    )  # fmt: skip
    seen = {maps[0].label_names[i] for m in maps for i in m.labels.unique().tolist()}
    assert {"myometrium", "endometrium", "cervix", "urine", "fibroid"} <= seen
    assert not {"prostate_peripheral", "prostate_transition", "seminal_vesicle"} & seen
    assert "female_pelvis" in maps[0].record["stations"]
    with pytest.raises(ValueError, match="'female_pelvis' takes the place of 'prostate'"):
        Body(3, tuple(pt.PatientSpec(a, "healthy", 3) for a in ("prostate", "female_pelvis")))


def test_a_heart_goes_with_either_pelvis():
    """Without a thorax nothing is joined under the diaphragm, and the body is still whole."""
    body = Body(3, tuple(pt.PatientSpec(a, "healthy", 3) for a in ("heart", "female_pelvis")))
    assert not any("joined" in s.details for s in body.stations)
    maps = render_body(
        body, matrix=(120, 60), fov_mm=(960, 480), field_t=3.0, centre_mm=(0.0, 0.0, 165.0)
    )
    assert {"heart", "female_pelvis"} < set(maps[0].record["stations"])


def test_the_whole_aorta_goes_through_the_diaphragm():
    layers = trunk_layers(
        render_body(
            Body(1), matrix=128, fov_mm=384.0, field_t=3.0, plane="axial", centre_mm=(3.0, 6.0, 110.0), slices=151, slice_mm=3.0, oversample=1
        )
    )  # fmt: skip
    heights = [m.record["volume"]["z_mm"] + 190.0 for m in layers]
    assert min(heights) < PELVIS + 3.0 and max(heights) > 330.0
    net = aa.whole_aorta_net(layers[0].record, seed=1)
    painted = aa.paint_in_chest(layers, {"aorta_net": net})
    flow = vessel_flow(
        painted, frames=2, profile="plug", speeds={"aorta_net": aa.aortic_speeds(net)}
    )
    carries = flow.record["nets"]["aorta_net"]["carries"]
    for name, share in net.outflow.items():
        assert carries[name] == pytest.approx(share, rel=0.05), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("sex", [(), ("female_pelvis",)], ids=["man", "woman"])
def test_cuda_puts_the_same_organs_under_the_diaphragm(sex):
    body = Body(2, tuple(pt.PatientSpec(p, "healthy", 2) for p in sex))
    for plane in ("axial", "coronal", "sagittal"):
        a, b = (
            render_body(
                body, matrix=160, fov_mm=440, field_t=3.0, plane=plane, centre_mm=(20.0, 0.0, 70.0), slices=2, slice_mm=30.0, device=d
            )
            for d in ("cpu", "cuda")
        )  # fmt: skip
        for p, q in zip(a, b, strict=True):
            assert float((p.labels != q.labels.cpu()).float().mean()) < 1e-4, plane
            assert float(((p.t1_ms - q.t1_ms.cpu()).abs() > 1e-2).float().mean()) < 1e-4, plane
