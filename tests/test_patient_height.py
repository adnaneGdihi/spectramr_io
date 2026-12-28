"""A drawn head height stretches the head along z about the reference slice, and is off by default."""

from __future__ import annotations

from dataclasses import replace

import pytest
from _patient import GRIDS, render

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume

FIELDS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")
SPEC = pt.PatientSpec("brain", "multiple_sclerosis", 3)
TALL = replace(SPEC, head_height_cv=pt.HEAD_HEIGHT_CV)


def same(a, b):
    return all(torch.equal(getattr(a, n), getattr(b, n)) for n in FIELDS)


def volume(spec, slice_mm, slices=5, device="cpu"):
    return render_volume(
        spec, **GRIDS["brain"], slices=slices, slice_mm=slice_mm, field_t=3.0, device=device
    )


def test_a_spread_of_zero_is_the_head_without_one():
    zero = replace(SPEC, head_height_cv=0.0)
    for index in (-2, 0, 1):
        assert same(render(zero, slice_index=index), render(SPEC, slice_index=index))
    assert "head_height_scale" not in render(SPEC).record


def test_the_reference_slice_stays_and_the_others_move():
    assert same(render(TALL), render(SPEC))
    assert not same(render(TALL, slice_index=2), render(SPEC, slice_index=2))


def test_a_slice_is_the_one_at_its_height_over_the_scale():
    scale = render(TALL).record["head_height_scale"]
    assert scale != 1.0
    for tall, plain in zip(volume(TALL, 10.0 * scale), volume(SPEC, 10.0), strict=True):
        cells = float((tall.labels != plain.labels).float().mean())
        assert cells < 1e-4  # the height itself is rounded


def test_the_record_is_stretched_with_the_head():
    tall, plain = render(TALL).record, render(SPEC).record
    scale = tall["head_height_scale"]
    for name in ("pial_semi_axes_mm", "head_semi_axes_mm"):
        x, y, z = plain[name]
        assert tall[name] == pytest.approx([x, y, z * scale])
    assert plain["pial_semi_axes_mm"][2] == pytest.approx(59.1)
    assert tall["lesion_volume_mm3"] == pytest.approx(plain["lesion_volume_mm3"] * scale)
    moved = 0
    for a, b in zip(tall["lesions"], plain["lesions"], strict=True):
        assert a["centre_mm"] == pytest.approx([*b["centre_mm"][:2], b["centre_mm"][2] * scale])
        moved += b["centre_mm"][2] != 0
    assert moved


def test_the_drawn_spread_is_the_one_asked_for():
    small = {"matrix": 8, "fov_mm": 224, "field_t": 3.0, "oversample": 1}
    drawn = torch.tensor([
        pt.render_patient(pt.PatientSpec("brain", "healthy", s, head_height_cv=0.05), **small)
        .record["head_height_scale"] for s in range(600)
    ])  # fmt: skip
    assert float((drawn - 1).abs().max()) <= 0.1 + 1e-6
    # A normal draw clipped at two deviations has 0.96 of its deviation.
    assert float(drawn.std()) == pytest.approx(0.048, rel=0.08)
    assert float(drawn.mean()) == pytest.approx(1.0, abs=0.006)


@pytest.mark.parametrize("cv", [-0.01, 0.11, float("nan")])
def test_an_impossible_spread_is_refused(cv):
    with pytest.raises(ValueError, match="head_height_cv must be in"):
        render(replace(SPEC, head_height_cv=cv))


def test_another_anatomy_is_refused():
    with pytest.raises(ValueError, match="head_height_cv is a brain option"):
        render(pt.PatientSpec("knee", "healthy", 0, head_height_cv=0.05))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_the_gpu_draws_the_same_head():
    host, device = volume(TALL, 6.0), volume(TALL, 6.0, device="cuda")
    for a, b in zip(host, device, strict=True):
        assert float((a.labels != b.labels.cpu()).float().mean()) < 1e-3
        assert a.record["head_height_scale"] == b.record["head_height_scale"]
