"""Blood by its age: stages, sizes, the rim, microbleeds, a lesion that bleeds. Values against the table."""

from __future__ import annotations

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.blood_products import MAGNETIC, STAGES, magnetic_table, stage_of
from spectramr_io.haemorrhage import CLOT, OEDEMA, insert_haemorrhage, insert_microbleeds
from spectramr_io.lesion_insert import insert_lesion, irregular_mask
from spectramr_io.patient_course import Bleeding, course
from spectramr_io.patient_treatments import Radiotherapy
from spectramr_io.patient_volume import render_volume
from spectramr_io.stroke_course import knotted
from spectramr_io.tissue_ops import tissue_mask


def brain(pathology="healthy", seed=3, **kw):
    return render(pt.PatientSpec("brain", pathology, seed), **{"matrix": 112, **kw})


def test_the_stages_follow_the_age():
    ages = (0.5, 2, 5, 10, 100)
    assert [stage_of(a) for a in ages] == [name for _, name in STAGES]
    for wrong in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="age of blood"):
            stage_of(wrong)


def test_the_relaxation_has_the_signs_of_the_stages():
    # Long T1 and T2; long, short; short, short; short, long (Bradley 1993); haemosiderin: short T2.
    want = [(1, 1), (1, -1), (-1, -1), (-1, 1)]
    for (_, name), (t1, t2) in zip(STAGES, want, strict=False):
        ratios = MAGNETIC[name].ratios()
        assert (ratios["t1"] - 1) * t1 > 0 and (ratios["t2"] - 1) * t2 > 0, name
    assert MAGNETIC["haemosiderin"].ratios()["t2"] < 1


def test_every_value_has_a_status():
    rows = magnetic_table()
    assert {r["status"] for r in rows} == {"source", "assumption"}
    assert all(bool(r["reference"]) == (r["status"] == "source") for r in rows)
    assert set(rows[0]) == set(pt.tissue_table()[0])


@pytest.mark.parametrize("age,label", [(2.0, "haemorrhage_acute"), (100.0, "haemorrhage_chronic")])
def test_blood_takes_the_values_of_its_stage(age, label):
    maps = brain()
    mask = irregular_mask(maps, (112, 150), 10.0, seed=1) & (maps.pd > 0)
    out = insert_haemorrhage(maps, mask, age_days=age)
    white = maps.t2_ms[tissue_mask(maps, "white_matter")].median()
    assert float(out.t2_ms[112, 150] / white) == pytest.approx(MAGNETIC[label].t2, rel=1e-3)
    assert out.label_names[int(out.labels[112, 150])] == label
    rim = tissue_mask(out, "haemosiderin")
    assert bool(rim.any()) == (age > 14)
    assert out.record["inserted"][0]["kind"] == label
    if age > 14:  # about 2 mm thick, all along the border
        inner = tissue_mask(out, label)
        r = [float((m.sum() * 1.0 / torch.pi).sqrt()) for m in (inner | rim, inner)]
        assert r[0] - r[1] == pytest.approx(2.0, abs=0.7)


def test_calcium_is_a_lesion_kind():
    maps = brain()
    out = insert_lesion(maps, irregular_mask(maps, (112, 150), 4.0, seed=1), kind="calcification")
    assert float(out.pd[112, 150]) < 0.5 * float(maps.pd[112, 150])


def test_a_haematoma_pushes_swells_and_clears():
    maps, days = brain(), [0, 1, 12, 90]
    states = course(maps, days, kind="haemorrhage", seed=1)
    notes = [s.record["course"] for s in states]
    n = notes[0]["blood_area_mm2"]
    for day, note in zip(days, notes, strict=True):
        assert note["stage"] == stage_of(day)
        assert note["blood_area_mm2"] == pytest.approx(n * knotted(CLOT, day) ** (2 / 3), rel=0.02)
        both = (knotted(CLOT, day) + knotted(OEDEMA, day)) ** (2 / 3) * n
        assert note["blood_area_mm2"] + note["oedema_area_mm2"] == pytest.approx(both, rel=0.02)
        assert note["added_area_mm2"] == pytest.approx(note["blood_area_mm2"], rel=0.02)
    # The brain around keeps its area: the CSF gives way.
    white = [int(tissue_mask(m, "white_matter", "oedema").sum()) for m in (maps, states[0])]
    assert white[1] > white[0] - 0.4 * n


def test_a_held_haematoma_starts_where_it_is():
    maps = brain()
    mask = irregular_mask(maps, (112, 150), 9.0, seed=1) & tissue_mask(maps, "white_matter")
    held = insert_haemorrhage(maps, mask, age_days=0)
    start = course(held, [0, 30], kind="haemorrhage", seed=1)[0]
    blood = tissue_mask(start, "haemorrhage_hyperacute")
    assert float((blood & mask).sum() / mask.sum()) > 0.95
    assert start.record["course"]["added_area_mm2"] == 0


def test_microbleeds_are_seeded_and_refuse_coarse_cells():
    maps = brain()
    a, b, c = (insert_microbleeds(maps, 6, seed=s) for s in (1, 1, 2))
    assert torch.equal(a.t2_ms, b.t2_ms) and not torch.equal(a.t2_ms, c.t2_ms)
    sites = a.record["inserted"][0]["sites"]
    assert len(sites) == 6 and all(1.0 <= s["radius_mm"] <= 2.5 for s in sites)
    assert all(tissue_mask(a, "microbleed")[tuple(s["site"])] for s in sites)
    with pytest.raises(ValueError, match="wider than a microbleed"):
        insert_microbleeds(brain(matrix=64, oversample=1), 6, seed=1)
    stack = render_volume(pt.PatientSpec("brain", "healthy", 3), matrix=112, fov_mm=224, slices=3,
                          slice_mm=2.0, field_t=3.0)  # fmt: skip
    many = insert_microbleeds(stack, 20, seed=1)
    assert len(many) == 3 and all(tissue_mask(m, "microbleed").any() for m in many)


@pytest.mark.parametrize("kind", ["stroke", "tumour"])
def test_a_lesion_bleeds_from_its_day_on(kind):
    maps = brain(kind, seed=1)
    blood = Bleeding(day=3, radius_mm=4.0)
    dry = course(maps, [2, 3, 5], kind=kind, seed=0)
    wet = course(maps, [2, 5], kind=kind, seed=0, bleeding=blood)
    assert torch.equal(dry[0].t2_ms, wet[0].t2_ms)
    bled = tissue_mask(wet[1], "haemorrhage_acute")
    assert bled.sum() > 10 and ((dry[2].lesion >= 0.5) | ~bled).all()
    assert wet[1].record["course"]["bleeding"]["day"] == 3
    alone = course(maps, [5], kind=kind, seed=0, bleeding=blood)[0]
    assert torch.equal(alone.labels, wet[1].labels)


def test_petechiae_are_many_small_bodies():
    maps = brain("stroke", seed=4)
    petechiae = Bleeding(day=2, radius_mm=1.0, count=12)
    out = course(maps, [3], kind="stroke", seed=0, bleeding=petechiae)[0]
    assert len(out.record["course"]["bleeding_sites"]) == 12


def test_what_cannot_bleed_is_refused():
    maps = brain()
    with pytest.raises(ValueError, match="'multiple_sclerosis' takes no bleeding"):
        course(maps, [1], kind="multiple_sclerosis", seed=0, bleeding=Bleeding())
    with pytest.raises(TypeError, match="bleeding is a Bleeding"):
        course(maps, [1], kind="stroke", seed=0, bleeding=3.0)  # ty: ignore[invalid-argument-type]
    gone = Radiotherapy(clearance_days=0)
    with pytest.raises(ValueError, match="no lesion to bleed into on day 45"):
        course(maps, [60], kind="tumour", seed=0, treatment=gone, bleeding=Bleeding(day=45))
    for wrong in ({"day": -1}, {"radius_mm": 0}, {"count": 0}):
        with pytest.raises(ValueError, match="bleeding"):
            Bleeding(**wrong)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    def states(device):
        maps = brain(device=device)
        bled = course(maps, [5], kind="stroke", seed=0, bleeding=Bleeding())
        return [*course(maps, [2, 60], kind="haemorrhage", seed=1), *bled,
                insert_microbleeds(maps, 6, seed=1)]  # fmt: skip

    for a, b in zip(states("cpu"), states("cuda"), strict=True):
        assert b.t2_ms.is_cuda and float((a.labels != b.labels.cpu()).float().mean()) < 2e-3
