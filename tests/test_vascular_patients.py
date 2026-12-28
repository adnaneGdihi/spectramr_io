"""The drawn haemorrhage, white-matter disease and dementia patterns, and the places of a tumour."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.blood_products import HAEMOSIDERIN, MAGNETIC, STAGES
from spectramr_io.tissue_ops import tissue_mask


def patient(pathology, seed=3, device="cpu", matrix=112, **more):
    spec = pt.PatientSpec("brain", pathology, seed, **more)
    return pt.render_patient(spec, matrix=matrix, fov_mm=224, field_t=3.0, device=device)


def count(maps, *names):
    return int(tissue_mask(maps, *names).sum())


@pytest.mark.parametrize("pathology", ["tumour", "haemorrhage"])
def test_severity_moves_no_centre(pathology):
    for seed in range(6):
        more = {"stage": "acute"} if pathology == "haemorrhage" else {}
        got = [patient(pathology, seed, matrix=16, severity=s, **more).record["centre_mm"] for s in (0.05, 0.5, 1.0)]  # fmt: skip
        assert got[0] == got[1] == got[2]


def test_the_blood_has_the_values_of_its_table():
    white = patient("healthy", tissue_cv=0.0)
    base = {q: float(getattr(white, q)[tissue_mask(white, "white_matter")][0]) for q in ("t1_ms", "t2_ms", "pd", "adc")}  # fmt: skip
    for _, label in STAGES:
        maps = patient("haemorrhage", stage=label.removeprefix("haemorrhage_"), tissue_cv=0.0)
        shown = {label, HAEMOSIDERIN} if label.endswith("chronic") else {label}
        for name in shown:
            at = tissue_mask(maps, name)
            assert bool(at.any()), name
            for (q, v), want in zip(base.items(), MAGNETIC[name].ratios().values(), strict=True):
                assert float(getattr(maps, q)[at][0]) / v == pytest.approx(want, rel=1e-3), (
                    name,
                    q,
                )


def test_fresh_blood_pushes_the_brain_aside_and_an_old_one_does_not():
    fresh = patient("haemorrhage", stage="acute", severity=0.8)
    old = patient("haemorrhage", stage="chronic", severity=0.8)
    assert fresh.record["displacement_mm"] == pytest.approx(0.5 * fresh.record["radius_mm"])
    assert old.record["displacement_mm"] == 0
    assert count(fresh, "oedema") > 0 == count(old, "oedema")
    with pytest.raises(ValueError, match="one mass effect"):
        patient("haemorrhage", also=(pt.Disease("tumour"),))


def test_a_mild_white_matter_disease_is_a_part_of_a_severe_one():
    mild, severe = (patient("white_matter_disease", severity=s) for s in (0.2, 0.9))
    a, b = (tissue_mask(m, "white_matter_disease") for m in (mild, severe))
    assert 0 < int(a.sum()) < int(b.sum()) and not bool((a & ~b).any())
    healthy = patient("healthy")
    assert not bool((b & ~tissue_mask(healthy, "white_matter")).any())


def test_the_patterns_of_a_dementia():
    plain, temporal, frontal, posterior = (
        patient("dementia", severity=0.8, details=("hippocampus",), stage=s)
        for s in (None, "temporal", "frontal", "posterior")
    )
    assert torch.equal(plain.labels, temporal.labels) and torch.equal(plain.t1_ms, temporal.t1_ms)
    middle = plain.pd.shape[0] // 2

    def front(maps):
        cells = tissue_mask(maps, "ventricle")
        return int(cells[:middle].sum()) / int(cells.sum())

    assert front(frontal) > front(temporal) > front(posterior)


def test_a_hypertrophic_heart_ejects_more_than_a_healthy_one():
    from spectramr_io.heart_function import HeartFunction

    def ejected(pathology, **more):
        spec = pt.PatientSpec("heart", pathology, 3, **more)
        maps = pt.render_patient(spec, matrix=32, fov_mm=300, field_t=1.5)
        return maps.record["heart"]["ejection_fraction"]

    healthy = ejected("healthy", heart=HeartFunction())
    # Medians of 0.69 in patients and 0.60 in controls (10.1017/S1047951119002397).
    for severity in (0.01, 0.5, 1.0):
        thick = ejected("hypertrophic_cardiomyopathy", severity=severity)
        assert healthy < thick and 0.63 <= thick <= 0.74


def test_an_infarct_in_a_dilated_heart_and_not_in_a_hypertrophic_one():
    def heart(first):
        spec = pt.PatientSpec("heart", first, 3, also=(pt.Disease("infarct"),))
        return pt.render_patient(spec, matrix=128, fov_mm=300, field_t=1.5)

    assert set(pt.disease_masks(heart("dilated_cardiomyopathy"))) >= {"infarct"}
    with pytest.raises(ValueError, match="only with a dilated one"):
        heart("hypertrophic_cardiomyopathy")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("pathology", ["haemorrhage", "white_matter_disease"])
def test_cuda_draws_the_labels_of_the_cpu(pathology):
    a, b = (patient(pathology, device=d) for d in ("cpu", "cuda"))
    assert float((a.labels != b.labels.cpu()).double().mean()) < 1e-4
