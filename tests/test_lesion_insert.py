"""Lesion insertion: the values against the tissue table, the mask that was asked for, refusals."""

from __future__ import annotations

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import lesion_insert as li
from spectramr_io import patient_twin as pt
from spectramr_io.measured_maps import table_value
from spectramr_io.tissue_maps import slab


def healthy(device="cpu"):
    return render(pt.PatientSpec("brain", "healthy", 0), device=device)


def site_mask(maps, radius_mm=10.0, seed=1):
    return li.irregular_mask(maps, li.random_site(maps, 2, "white_matter"), radius_mm, seed=seed)


@pytest.mark.parametrize("kind", ["ms_lesion", "tumour_core"])
def test_a_hard_mask_takes_the_table_ratios_of_white_matter(kind):
    maps = healthy()
    mask = site_mask(maps)
    out = li.insert_lesion(maps, mask, kind=kind, edge_mm=0)
    white = li.tissue_mask(maps, "white_matter")
    inside = mask & (maps.pd > 0)
    for q, got, host in (("t2", out.t2_ms, maps.t2_ms), ("adc", out.adc, maps.adc)):
        suffix = "_ratio" if q == "adc" else "_ratio_low"
        want = float(host[white].median()) * table_value(kind, q + suffix, 3.0)
        torch.testing.assert_close(got[inside], torch.full_like(got[inside], want))
    assert torch.equal(out.t2_ms[~inside], maps.t2_ms[~inside])
    assert torch.equal(out.lesion, inside.float())
    assert (out.labels[inside] == out.label_names.index(kind)).all()
    assert out.record["inserted"][0]["kind"] == kind and maps.lesion.sum() == 0


def test_the_edge_is_soft_and_lies_between_host_and_lesion():
    maps = healthy()
    mask = site_mask(maps)
    soft = li.insert_lesion(maps, mask, kind="ms_lesion", edge_mm=2.0)
    part = (soft.lesion > 0.01) & (soft.lesion < 0.99)
    assert part.sum() > 50
    # The share of the mask that a Gaussian edge moves outside equals what it takes from inside.
    assert float(soft.lesion.sum()) == pytest.approx(float(mask.sum()), rel=0.02)


def test_an_irregular_mask_is_seeded_and_not_a_disc():
    maps = healthy()
    a, b, c = (site_mask(maps, seed=s) for s in (1, 1, 2))
    assert torch.equal(a, b) and not torch.equal(a, c)
    disc = li.irregular_mask(maps, li.random_site(maps, 2, "white_matter"), 10, seed=1,
                             irregularity=0)  # fmt: skip
    cell = (224 / 256) ** 2
    assert float(disc.sum()) * cell == pytest.approx(314.16, rel=0.03)
    assert (disc ^ a).sum() > 0.05 * disc.sum()


def test_refusals():
    maps = healthy()
    mask = site_mask(maps)
    with pytest.raises(ValueError, match="unknown kind 'abscess'"):
        li.insert_lesion(maps, mask, kind="abscess")
    with pytest.raises(ValueError, match="grid"):
        li.insert_lesion(maps, mask[:-1], kind="ms_lesion")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        li.insert_lesion(maps, mask * 2.0, kind="ms_lesion")
    with pytest.raises(ValueError, match="Slab"):
        li.insert_lesion(slab([maps, maps]), mask, kind="ms_lesion")
    with pytest.raises(ValueError, match="no cartilage"):
        li.insert_lesion(maps, mask, kind="cartilage_degenerated")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    a, b = (
        li.insert_lesion(m, site_mask(m), kind="stroke_chronic")
        for m in (healthy(), healthy("cuda"))
    )
    assert b.t2_ms.is_cuda
    torch.testing.assert_close(a.t2_ms, b.t2_ms.cpu())
    assert torch.equal(a.labels, b.labels.cpu())
