"""The diseases of `late_rows.rs` in the spine, the neck and the joints: hosts, growth with severity, recorded sizes; and the hip."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _patient import coords, healthy, label, render
from scipy import ndimage
from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume

#: Anatomy and pathology, with the tissues a lesion may take the place of.
SOFT = {"fat", "muscle"}
BONY = {"vertebral_marrow", "marrow", "bone"}
LESIONS = {
    ("lumbar_spine", "vertebral_fracture"): {"vertebral_marrow"},
    ("lumbar_spine", "vertebral_metastasis"): {"vertebral_marrow"},
    ("lumbar_spine", "modic_change"): {"vertebral_marrow"},
    ("lumbar_spine", "spinal_stenosis"): {"csf", "spinal_cord", "fat"},
    ("neck", "thyroid_nodule"): {"thyroid", *SOFT},
    ("neck", "lymph_node"): SOFT,
    ("neck", "cord_lesion"): {"spinal_cord"},
    ("hip", "avascular_necrosis"): {"marrow", "vertebral_marrow"},
    ("hip", "osteoarthritis"): {"cartilage", "fluid", "ligament", *BONY, *SOFT},
    ("hip", "labral_tear"): {"meniscus"},
    ("knee", "osteoarthritis"): {"cartilage", "fluid", "marrow", *SOFT},
    ("knee", "marrow_oedema"): {"marrow"},
    ("knee", "effusion"): {"fluid", *SOFT},
    ("shoulder", "labral_tear"): {"meniscus"},
}
#: These change more than the cells of the lesion: the fracture its body.
ALSO = {"vertebral_fracture"}


def of(key, seed=1, **kw):
    return pt.PatientSpec(key[0], key[1], seed, **kw)


@pytest.mark.parametrize("key", LESIONS, ids="-".join)
def test_a_lesion_lies_in_its_tissue_and_changes_nothing_else(key):
    for seed in range(5):
        spec = of(key, seed)
        m, plain = render(spec), healthy(spec)
        inside = m.lesion.numpy() > 0
        assert inside.any(), seed
        assert {plain.label_names[i] for i in np.unique(plain.labels.numpy()[inside])} <= LESIONS[
            key
        ]
        assert np.array_equal(inside, pt.disease_masks(m)[key[1]].numpy())
        if key[1] in ALSO:
            continue
        for name in ("t1_ms", "t2_ms", "pd", "labels"):
            got, was = (getattr(k, name).numpy()[~inside] for k in (m, plain))
            assert np.array_equal(got, was), name


@pytest.mark.parametrize("key", [k for k in LESIONS if k[1] not in ALSO], ids="-".join)
def test_severity_makes_the_lesion_larger(key):
    area = [float(render(of(key, 5, severity=s)).lesion.sum()) for s in (0.1, 0.5, 1.0)]
    assert area[0] < area[1] < area[2]


def test_a_fracture_takes_height_from_the_front_of_one_body():
    spec = of(("lumbar_spine", "vertebral_fracture"), 2, severity=1.0)
    m, plain = render(spec), healthy(spec)
    y, x = coords(m)
    cx, cy, _ = m.record["centre_mm"]
    near = (np.abs(y - cy) < 20) & (np.abs(x - cx) < 14)
    bone = [
        (label(k, "vertebral_marrow") | label(k, "vertebral_fracture") | label(k, "bone")) & near
        for k in (m, plain)
    ]
    pixel = m.fov_mm[0] / m.labels.shape[0]

    def tall(mask, side):
        return mask[:, np.abs(x[0] - cx - side * 10) < 1.5].sum(0).mean() * pixel

    front = tall(bone[1], -1) - tall(bone[0], -1)
    back = tall(bone[1], 1) - tall(bone[0], 1)
    lost = m.record["height_lost"] * m.record["vertebra_height_mm"]
    assert 0.6 * lost < front < lost and back < 0.35 * lost


def test_a_stenosis_leaves_the_recorded_part_of_the_sac():
    spec = of(("lumbar_spine", "spinal_stenosis"), 2, severity=1.0)
    m = render(spec)
    y, x = coords(m)
    at = m.record["disc_centres_mm"][m.record["disc"]]
    row = np.abs(y - (at[1])) < 3
    water = (label(m, "csf") | label(m, "spinal_cord")) & row & (x > at[0] + 12)
    pixel = m.fov_mm[0] / m.labels.shape[0]
    assert water.sum() / (row[:, 0].sum()) * pixel == pytest.approx(
        m.record["canal_depth_mm"], rel=0.35
    )


def test_a_slip_moves_the_bodies_above_and_not_those_below():
    m = render(of(("lumbar_spine", "spondylolisthesis"), 2, severity=1.0))
    plain = render(pt.PatientSpec("lumbar_spine", "healthy", 2))
    moved = {
        n: plain.record["disc_centres_mm"][n][0] - c[0]
        for n, c in m.record["disc_centres_mm"].items()
    }
    assert moved["L3/L4"] == pytest.approx(16.0) and moved["L4/L5"] == pytest.approx(8.0)
    assert moved["L5/S1"] == 0
    assert not (m.lesion > 0).any()


@pytest.mark.parametrize("stage,t1,t2", [("type_1", 1, 1), ("type_2", -1, 1), ("type_3", 1, -1)])
def test_the_modic_types_are_told_apart_by_t1_and_t2(stage, t1, t2):
    m = render(of(("lumbar_spine", "modic_change"), 2, stage=stage))
    own, host = label(m, "modic_change"), label(m, "vertebral_marrow")
    for q, sign in ((m.t1_ms, t1), (m.t2_ms, t2)):
        assert (np.median(q.numpy()[own]) - np.median(q.numpy()[host])) * sign > 0


def test_a_disease_of_two_joints_is_that_of_the_anatomy():
    for name in ("osteoarthritis", "labral_tear"):
        assert {a for a, p, _ in pt.list_patients() if p == name} == {
            "hip",
            {"osteoarthritis": "knee", "labral_tear": "shoulder"}[name],
        }
    with pytest.raises(ValueError, match="osteoarthritis"):
        render(pt.PatientSpec("brain", "osteoarthritis", 1))


def hip(seed=1, pathology="healthy", severity=None, device="cpu"):
    spec = pt.PatientSpec("hip", pathology, seed, severity=severity)
    return render_volume(
        spec,
        matrix=400,
        fov_mm=400,
        slices=41,
        slice_mm=2.0,
        field_t=3.0,
        oversample=1,
        device=device,
    )


def test_the_cartilage_of_a_hip_has_the_recorded_thickness():
    m = render(pt.PatientSpec("hip", "healthy", 1), matrix=1024)
    pixel = 400 / m.labels.shape[1]
    cx, cy, _ = m.record["head_centres_mm"]["left"]
    grey = label(m, "cartilage")
    col = grey[:, round(cx / pixel + grey.shape[1] / 2)]
    y = coords(m)[0][:, 0]
    above = col & (y < cy) & (y > cy - 40)
    # Two layers, that of the head and that of the cup.
    assert above.sum() * pixel == pytest.approx(2 * m.record["cartilage_mm"], abs=1.2 * pixel)
    _runs, n = ndimage.label(above)
    assert n == 2


def test_both_femurs_are_whole_and_mirror_images():
    m = render(pt.PatientSpec("hip", "healthy", 1))
    marrow = label(m, "marrow") | label(m, "vertebral_marrow")
    grey = label(m, "cartilage")
    assert (grey == grey[:, ::-1]).mean() > 0.995 and (marrow == marrow[:, ::-1]).mean() > 0.98


def test_dead_bone_lies_in_the_head_of_one_femur():
    m = render(pt.PatientSpec("hip", "avascular_necrosis", 1, severity=0.9))
    y, x = coords(m)
    side = {"positive_x": "left", "negative_x": "right"}[m.record["side"]]
    cx, cy, _ = m.record["head_centres_mm"][side]
    dead = label(m, "necrotic_bone")
    assert dead.any() and np.hypot(x - cx, y - cy)[dead].max() < m.record["head_radius_mm"]


@pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
@pytest.mark.parametrize("name", ["healthy", "osteoarthritis"])
def test_the_gpu_draws_the_same_hip(name):
    host, device = hip(pathology=name), hip(pathology=name, device="cuda")
    for a, b in zip(host, device, strict=True):
        assert float((a.labels == b.labels.cpu()).float().mean()) > 0.9999
