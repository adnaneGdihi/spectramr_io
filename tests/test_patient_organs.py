"""The breast, the lumbar spine, the neck, the shoulder, the pancreas and the fetus: what is drawn, what a
lesion changes, how the rest of the library takes them and what is refused."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from _patient import GRIDS, label, render, spin_echo
from _twin_helpers import sequence
from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io.lesion_carry import rest_points
from spectramr_io.patient_susceptibility import patient_b0
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition, scan
from spectramr_io.tissue_dephasing import with_r2_prime
from spectramr_io.tissue_pools import tissue_pools

SHOWN = {
    "breast": "fat muscle bone marrow csf lung myocardium blood fibroglandular",
    "lumbar_spine": "fat muscle bone csf bowel vertebral_marrow nucleus_pulposus annulus_fibrosus "
    "spinal_cord",
    "neck": "fat muscle bone csf blood cartilage gas vertebral_marrow spinal_cord thyroid",
    "shoulder": "fat muscle bone marrow cartilage meniscus fluid lung vertebral_marrow tendon",
    "fetus": "fat muscle bone marrow csf blood bowel myometrium amniotic_fluid placenta fetal_body "
    "fetal_grey_matter fetal_white_matter",
}
MAPS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")


def of(anatomy, seed=1, pathology="healthy", **kw):
    return pt.PatientSpec(anatomy, pathology, seed, **kw)


@pytest.mark.parametrize("anatomy", SHOWN)
def test_every_tissue_is_drawn_and_nothing_else(anatomy):
    for seed in range(12):
        m = render(of(anatomy, seed))
        found = {m.label_names[i] for i in m.labels.unique().tolist()}
        assert found == {"background", *SHOWN[anatomy].split()}, seed
        assert not m.lesion.any()
        # Skin does not reach the edges that the body does not cross.
        rims = {
            "breast": "tblr",
            "neck": "tblr",
            "fetus": "tblr",
            "lumbar_spine": "lr",
            "shoulder": "tr",
        }
        cells = m.labels.numpy()
        edges = {"t": cells[0], "b": cells[-1], "l": cells[:, 0], "r": cells[:, -1]}
        assert not any(edges[k].any() for k in rims[anatomy]), seed


@pytest.mark.parametrize("anatomy", SHOWN)
def test_a_seed_gives_one_patient_and_the_middle_of_its_volume(anatomy):
    one, again, other = (render(of(anatomy, s)) for s in (3, 3, 4))
    assert all(torch.equal(getattr(one, n), getattr(again, n)) for n in MAPS)
    assert one.record == again.record and not torch.equal(one.labels, other.labels)
    grid: dict[str, Any] = GRIDS[anatomy]
    layers = render_volume(of(anatomy, 3), slices=5, slice_mm=6.0, field_t=3.0, **grid)
    assert all(torch.equal(getattr(one, n), getattr(layers[2], n)) for n in MAPS)
    assert not torch.equal(layers[0].labels, layers[4].labels)
    if anatomy == "lumbar_spine":
        assert label(layers[0], "blood").any() and label(layers[4], "blood").any()


@pytest.mark.parametrize(
    ("anatomy", "tissue", "t1", "t2", "slope"),
    [
        ("breast", "fibroglandular", 1256, 46, 0.4203),
        ("lumbar_spine", "vertebral_marrow", 586, 49, 0.1743),
        ("lumbar_spine", "nucleus_pulposus", 1500, 138.4, 0.4203),
        ("neck", "thyroid", 778, 70, 0.4203),
        ("shoulder", "tendon", 700, 20, 0.4203),
        ("fetus", "placenta", 1825, 60, 0.4203),
        ("fetus", "fetal_white_matter", 2400, 215.2, 0.3477),
        ("fetus", "amniotic_fluid", 3500, 1000, 0.0),
        ("abdomen", "pancreas", 725, 43, 0.4203),
    ],
)
def test_values_are_the_tabled_ones_and_scale_with_the_field(anatomy, tissue, t1, t2, slope):
    spec = of(anatomy, 4, tissue_cv=0.0, pancreas=anatomy == "abdomen")
    high, low = render(spec), render(spec, field_t=1.5)
    cells = label(high, tissue)
    assert high.t1_ms.numpy()[cells] == pytest.approx(t1)
    assert high.t2_ms.numpy()[cells] == pytest.approx(t2)
    assert low.t1_ms.numpy()[cells] == pytest.approx(t1 * 0.5**slope, rel=1e-5)
    assert high.record["relaxation_status"] == "assumption"


def test_a_sourced_value_names_its_paper_and_the_rest_is_an_assumption():
    rows = {(r["name"], r["quantity"]): r for r in pt.tissue_table()}
    for name in (
        "fibroglandular",
        "vertebral_marrow",
        "cord_white",
        "pancreas",
        "myometrium",
        "placenta",
    ):
        for q in ("t1", "t2"):
            assert rows[name, q]["status"] == "source" and rows[name, q]["reference"], (name, q)
    for name, q in (
        ("thyroid", "t2"),
        ("tendon", "t1"),
        ("nucleus_pulposus", "t1"),
        ("fetal_body", "t2"),
    ):
        assert (rows[name, q]["status"], rows[name, q]["reference"]) == ("assumption", "")


def test_the_pancreas_takes_only_the_place_of_fat_and_moves_with_the_breath():
    for seed in range(8):
        plain, own = (render(of("abdomen", seed, pancreas=on)) for on in (False, True))
        there = label(own, "pancreas")
        area = there.sum() * (400 / 256) ** 2 / 100
        assert 6 < area < 30, "cm^2"
        assert set(np.unique(plain.labels.numpy()[there])) == {plain.label_names.index("fat")}
        for name in MAPS:
            assert np.array_equal(
                getattr(own, name).numpy()[~there], getattr(plain, name).numpy()[~there]
            )
        assert {k: v for k, v in own.record.items() if not k.startswith("pancreas")} == plain.record
    out, full = (render(of("abdomen", 1, pancreas=True), phase=(b, 0.0)).record for b in (0.0, 1.0))
    moved = out["pancreas_centre_mm"][2] - full["pancreas_centre_mm"][2]
    assert moved == pytest.approx(0.6 * out["breathing_mm"])


def test_a_fetus_grows_and_the_womb_follows_the_breath():
    seen = {
        r["gestational_weeks"]: r
        for r in (render(of("fetus", s), matrix=32).record for s in range(30))
    }
    weeks = sorted(seen)
    assert weeks[0] < 26 and weeks[-1] > 34
    assert {r["placenta"] for r in seen.values()} == {"anterior", "posterior"}
    axes = [seen[w]["fetal_brain_axes_mm"][0] for w in weeks]
    assert axes == sorted(axes)
    grid: dict[str, Any] = {
        "matrix": 48,
        "fov_mm": 420,
        "slices": 44,
        "slice_mm": 7.0,
        "field_t": 3.0,
    }

    def height(breath):
        stack = render_volume(of("fetus", 2), phase=(breath, 0.0), **grid)
        area = np.array([(label(m, "fetal_white_matter")).sum() for m in stack], float)
        return (area * np.arange(44) * 7.0).sum() / area.sum(), stack[22].record

    (rest, before), (moved, after) = height(0.0), height(1.0)
    shift = before["uterus_centre_mm"][2] - after["uterus_centre_mm"][2]
    assert shift == pytest.approx(0.4 * before["breathing_mm"])
    assert rest - moved == pytest.approx(shift, abs=1.0)
    back = rest_points(before, after, *after["fetal_head_centre_mm"])
    assert back == pytest.approx(before["fetal_head_centre_mm"])


def test_the_field_of_every_anatomy_is_finite_and_follows_b0():
    for anatomy in SHOWN:
        args: dict[str, Any] = {"matrix": 32, "fov_mm": float(GRIDS[anatomy]["fov_mm"])}
        one, half = (patient_b0(of(anatomy, 2), field_t=f, **args) for f in (3.0, 1.5))
        assert bool(one.isfinite().all()) and float(one.abs().max()) > 5.0, anatomy
        assert torch.allclose(2 * half, one, atol=0.01 * float(one.abs().max()))


@pytest.mark.parametrize("anatomy", SHOWN)
def test_a_scan_holds_the_signal_of_every_tissue(anatomy):
    fov = float(GRIDS[anatomy]["fov_mm"])
    m = render(of(anatomy, 1), matrix=32)
    got = scan(
        sequence(ny=32, nx=32, fov_mm=(fov, fov)),
        m,
        ScannerCondition(3.0, n_coils=1, coil_seed=None),
        noise_seed=None,
    )
    want = spin_echo(m, got.b_value).sum() / (4 * 32)
    assert float(got.kspace[0, 16, 16].abs()) == pytest.approx(want, rel=1e-4)


def test_dephasing_takes_the_tendon_as_measured_and_marks_the_rest():
    notes = with_r2_prime(render(of("shoulder", 1, "cuff_tear"))).record["r2_prime"]["tissues"]
    assert (notes["tendon"]["value"], notes["tendon"]["status"]) == (14.8, "measured")
    assert notes["cuff_tear"]["grew_in"] == "fluid"
    notes = with_r2_prime(render(of("fetus", 1))).record["r2_prime"]["tissues"]
    assert notes["placenta"]["status"] == "assumption"
    with pytest.raises(ValueError, match="no T2. was measured at 3.0 T for .*placenta"):
        with_r2_prime(render(of("fetus", 1)), "measured")


def test_exchange_values_are_refused_by_name():
    for anatomy, name in (("breast", "fibroglandular"), ("neck", "thyroid"), ("fetus", "placenta")):
        with pytest.raises(ValueError, match=f"no exchange values are known for .*{name}"):
            tissue_pools(render(of(anatomy, 1)))


def test_refusals_name_the_reason():
    with pytest.raises(ValueError, match="pancreas is an abdomen option"):
        render(of("heart", 0, pancreas=True))
    with pytest.raises(ValueError, match="breast_cancer' belongs to anatomy 'breast'"):
        render(of("prostate", 0, "breast_cancer"))
    for anatomy in ("breast", "lumbar_spine", "neck", "shoulder"):
        with pytest.raises(ValueError, match="does not move with the breath"):
            render(of(anatomy, 0), phase=(0.5, 0.0))
    with pytest.raises(ValueError, match="does not move with the beat"):
        render(of("fetus", 0), phase=(0.0, 0.5))
    with pytest.raises(ValueError, match="cuff_tear needs a pixel of at most 1.5 mm"):
        render(of("shoulder", 0, "cuff_tear"), matrix=64)
    with pytest.raises(ValueError, match="neck has no cited values at 7 T"):
        render(of("neck", 0), field_t=7.0)
    with pytest.raises(ValueError, match="a volume reaches 60 mm"):
        render_volume(of("neck", 0), matrix=16, fov_mm=200, slices=3, slice_mm=61.0, field_t=3.0)


@pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA build and a GPU"
)
def test_a_pancreas_and_a_volume_are_the_same_on_cuda():
    grid: dict[str, Any] = {
        "matrix": 64,
        "fov_mm": 400,
        "slices": 5,
        "slice_mm": 8.0,
        "field_t": 1.5,
    }
    for spec in (
        of("abdomen", 2, pancreas=True),
        of("fetus", 2),
        of("lumbar_spine", 2, "disc_herniation"),
    ):
        size: dict[str, Any] = (
            grid | {"matrix": 208, "fov_mm": 300} if spec.anatomy == "lumbar_spine" else grid
        )
        host, device = (render_volume(spec, device=d, **size) for d in ("cpu", "cuda"))
        for a, b in zip(host, device, strict=True):
            same = a.labels == b.labels.cpu()
            assert float((~same).float().mean()) <= 1e-4
            assert all(torch.equal(getattr(a, n)[same], getattr(b, n).cpu()[same]) for n in MAPS)
