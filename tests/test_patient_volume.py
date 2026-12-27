"""Volumes: the centre slice is the 2-D patient, lesions are bodies, and the low-field knee."""

from __future__ import annotations

import pytest
from _patient import GRIDS, label, render

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume

FIELDS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")
PATIENTS = [
    ("brain", "multiple_sclerosis"),
    ("brain", "stroke"),
    ("brain", "tumour"),
    ("knee", "cartilage_damage"),
]


def volume(spec, slices, slice_mm, **kw):
    return render_volume(
        spec, **GRIDS[spec.anatomy], slices=slices, slice_mm=slice_mm, field_t=3.0, **kw
    )


@pytest.mark.parametrize(("anatomy", "pathology"), PATIENTS)
def test_the_centre_slice_is_the_2d_patient_bit_for_bit(anatomy, pathology):
    spec = pt.PatientSpec(anatomy, pathology, 3)
    one, flat = volume(spec, 1, 4.0)[0], render(spec)
    middle = volume(spec, 5, 4.0)[2]
    for name in FIELDS:
        assert torch.equal(getattr(one, name), getattr(flat, name)), name
        assert torch.equal(getattr(middle, name), getattr(flat, name)), name
    assert one.slice_mm == 4.0 and one.record["volume"]["z_mm"] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
@pytest.mark.parametrize(("anatomy", "pathology"), PATIENTS)
def test_the_slices_of_one_launch_are_those_of_a_launch_each(anatomy, pathology):
    """A slice that misses a lesion has fewer rows than one that meets it."""
    spec = pt.PatientSpec(anatomy, pathology, 3)
    stack = volume(spec, 9, 4.0, device="cuda")
    for i in (0, 4, 6, 8):
        one = volume(spec, 1, 4.0, device="cuda", offset=i - 4)[0]
        for name in FIELDS:
            assert torch.equal(getattr(stack[i], name), getattr(one, name)), (i, name)


@pytest.mark.parametrize(
    ("anatomy", "pathology", "seed", "slice_mm"),
    [
        ("brain", "stroke", 4, 6.0),
        ("brain", "tumour", 3, 6.0),
        ("knee", "cartilage_damage", 3, 1.5),
    ],
)
def test_a_lesion_is_a_body_that_shrinks_and_ends(anatomy, pathology, seed, slice_mm):
    stack = volume(pt.PatientSpec(anatomy, pathology, seed, severity=0.5), 13, slice_mm)
    area = [float(m.lesion.sum()) for m in stack]
    middle = area[6]
    assert middle > 0 and area[0] == 0 and area[-1] == 0, area
    assert max(area) <= 1.1 * middle and area[4] > 0 and area[2] < middle, area


def test_the_anatomy_is_one_head():
    stack = volume(pt.PatientSpec("brain", "healthy", 1), 9, 5.0)
    heads = [float((~torch.from_numpy(label(m, "background"))).sum()) for m in stack]
    # An ellipsoid's section is largest at its centre.
    assert heads[4] > heads[0] and heads[4] > heads[-1]
    assert [m.record["volume"]["z_mm"] for m in stack] == [5.0 * k for k in range(-4, 5)]


def test_volume_refusals():
    spec = pt.PatientSpec("brain", "healthy", 0)
    with pytest.raises(ValueError, match="reaches 60 mm"):
        volume(spec, 27, 5.0)
    with pytest.raises(ValueError, match="slices must be a positive int"):
        volume(spec, 0, 5.0)
    with pytest.raises(ValueError, match="slice_mm must be positive"):
        volume(spec, 3, 0.0)


def knee(field_t, **kw):
    return render(pt.PatientSpec("knee", "cartilage_damage", 2, **kw), field_t=field_t)


def test_the_knee_adc_is_off_unless_asked_and_changes_nothing_else():
    off, on = knee(3.0), knee(3.0, knee_adc=True)
    for name in FIELDS:
        if name != "adc":
            assert torch.equal(getattr(off, name), getattr(on, name)), name
    assert not off.adc_known and off.adc.sum() == 0 and on.adc_known
    fluid = float(on.adc[torch.from_numpy(label(on, "fluid"))].median())
    assert fluid == pytest.approx(2.8e-3, rel=0.09)


@pytest.mark.parametrize("field_t", [0.064, 0.006])
def test_the_low_field_knee_follows_the_stated_rule(field_t):
    high, low = knee(3.0), knee(field_t)
    for name, exponent in (("muscle", 0.4203), ("fat", 0.1743), ("cartilage", 0.4203)):
        cells = torch.from_numpy(label(high, name))
        ratio = float((low.t1_ms[cells] / high.t1_ms[cells]).median())
        assert ratio == pytest.approx((field_t / 3.0) ** exponent, rel=1e-4), name
    assert torch.equal(low.t2_ms, high.t2_ms) and torch.equal(low.pd, high.pd)
    # A lesion keeps its 3 T ratio to the host.
    lesion = torch.from_numpy(label(high, "cartilage_damage"))
    assert lesion.any()
    ratio = low.t1_ms[lesion] / high.t1_ms[lesion]
    assert float(ratio.max()) <= 1.0 and float(ratio.min()) >= (field_t / 3.0) ** 0.4203 * 0.999
    assert low.record["relaxation_status"] == "assumption"
    rows = {(r["name"], r["quantity"]): r for r in pt.tissue_table(field_t)}
    assert rows["muscle", "t1"]["status"] == "extrapolated"
    assert rows["cartilage", "t1"]["status"] == "assumption"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    spec = pt.PatientSpec("brain", "tumour", 3)
    for a, b in zip(volume(spec, 3, 7.0), volume(spec, 3, 7.0, device="cuda"), strict=True):
        assert b.t2_ms.is_cuda
        assert float((a.labels != b.labels.cpu()).float().mean()) < 1e-3


def test_offset_moves_the_stack_by_whole_slices():
    spec = pt.PatientSpec("brain", "tumour", 3)
    whole, moved = (
        volume(spec, 9, 4.0),
        render_volume(spec, slices=3, slice_mm=4.0, offset=2, field_t=3.0, **GRIDS["brain"]),
    )
    assert [m.record["volume"]["z_mm"] for m in moved] == [4.0, 8.0, 12.0]
    for a, b in zip(moved, whole[5:8], strict=True):
        assert torch.equal(a.pd, b.pd) and torch.equal(a.lesion, b.lesion)
