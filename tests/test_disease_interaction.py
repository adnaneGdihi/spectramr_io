"""Diseases that act on each other: against each disease rendered alone."""

from __future__ import annotations

from dataclasses import replace

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume
from spectramr_io.tissue_ops import tissue_mask

MS = pt.Disease("multiple_sclerosis", severity=0.9)
STROKE = pt.Disease("stroke", stage="acute", hours=3.0)
MAPS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")


def pair(seed, *also, **kw):
    spec = pt.PatientSpec("brain", "tumour", seed, also=also)
    return [render(s, **kw) for s in (spec, replace(spec, interaction="combined"))]


def test_diseases_that_do_not_meet_are_the_same_to_the_bit():
    hidden, combined = pair(3, STROKE, MS)
    for name in MAPS:
        assert torch.equal(getattr(hidden, name), getattr(combined, name)), name
    assert combined.record["overlap_rule"] != hidden.record["overlap_rule"]


@pytest.mark.parametrize("seed", [0, 1])
def test_the_core_and_the_rim_replace_and_oedema_adds(seed):
    hidden, combined = pair(seed, STROKE, MS)
    solid = tissue_mask(hidden, "tumour_rim", "tumour_core")
    assert torch.equal(solid, tissue_mask(combined, "tumour_rim", "tumour_core"))
    for name in MAPS:
        assert torch.equal(getattr(hidden, name)[solid], getattr(combined, name)[solid]), name
    # What lay under the oedema shows now, in the values of both.
    both = tissue_mask(hidden, "oedema") & tissue_mask(combined, "stroke")
    assert both.sum() > 50
    alone = tissue_mask(combined, "stroke") & tissue_mask(hidden, "stroke")
    assert combined.t2_ms[both].median() > 1.4 * combined.t2_ms[alone].median()
    assert combined.t2_ms[both].median() > hidden.t2_ms[both].median()
    ratio = (combined.adc[both] / hidden.adc[both]).median()
    want = next(r["value"] for r in pt.tissue_table()
                if (r["name"], r["quantity"]) == ("stroke_acute", "adc_ratio"))  # fmt: skip
    assert float(ratio) == pytest.approx(want, rel=0.02)
    fluid = combined.t2_ms[tissue_mask(combined, "csf")].median()
    assert combined.t2_ms[combined.lesion > 0].max() <= fluid


def test_a_tumour_pushes_the_other_lesions_outwards():
    moved = []
    for seed in range(8):
        hidden, combined = pair(seed, MS)
        centre = hidden.record["diseases"][-1]["centre_mm"]
        gone, come = (
            tissue_mask(a, "ms_lesion", "ms_enhancing") & ~tissue_mask(b, "ms_lesion", "ms_enhancing")
            & ~tissue_mask(hidden, "tumour_rim", "tumour_core", "oedema")
            for a, b in ((hidden, combined), (combined, hidden))
        )  # fmt: skip
        if min(int(gone.sum()), int(come.sum())) < 5:
            continue
        at = torch.tensor([centre[1], centre[0]]) / hidden.fov_mm[0] * 256 + 128
        r = [float((m.nonzero() - at).norm(dim=1).mean()) for m in (gone, come)]
        moved.append(r[1] - r[0])
    assert moved and sum(moved) / len(moved) > 0.5


def test_a_volume_and_a_single_slice_agree():
    spec = pt.PatientSpec("brain", "stroke", 1, also=(MS,), interaction="combined")
    grid = {"matrix": 112, "fov_mm": 224, "field_t": 3.0}
    stack = render_volume(spec, slices=3, slice_mm=5.0, **grid)
    assert torch.equal(stack[1].t2_ms, pt.render_patient(spec, **grid).t2_ms)


def test_refusals_name_what_is_wrong():
    for spec, words in (
        (pt.PatientSpec("brain", "tumour", 1, also=(MS,), interaction="mixed"), "unknown interaction"),
        (pt.PatientSpec("brain", "tumour", 1, interaction="combined"), "needs a further disease"),
        (pt.PatientSpec("abdomen", "liver_lesion", 1, also=(pt.Disease("fatty_liver"),),
                        interaction="combined"), "not of 'abdomen'"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=words):
            render(spec)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    a, b = (pair(1, STROKE, MS, device=d)[1] for d in ("cpu", "cuda"))
    assert b.t2_ms.is_cuda and float((a.labels != b.labels.cpu()).float().mean()) < 1e-3
    same = a.labels == b.labels.cpu()
    torch.testing.assert_close(a.t2_ms[same], b.t2_ms.cpu()[same], rtol=1e-4, atol=1e-3)
