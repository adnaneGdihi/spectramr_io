"""Diseases of the abdomen and the pelvis: bodies in their host that grow with the severity, changed organs, and who may have two."""

import numpy as np
import pytest
import torch
from _patient import render
from _torso import KIDNEY, body, mask, ml
from spectramr_io import patient_twin as pt

UTERUS = ("myometrium", "junctional_zone", "endometrium", "cervix")
#: ``(anatomy, disease, its label, the healthy labels it lies in, the least share there)``. The rest of a mass bulges out.
FOCAL = [
    ("abdomen", "renal_cyst", "renal_cyst", (*KIDNEY, "urine"), 0.25),
    ("abdomen", "renal_cancer", "renal_cancer", (*KIDNEY, "urine"), 0.35),
    ("abdomen", "hydronephrosis", "hydronephrosis", (*KIDNEY, "urine", "fat", "blood"), 0.95),
    ("abdomen", "gallstones", "gallstone", ("bile",), 1.0),
    ("abdomen", "pancreatic_cancer", "pancreatic_cancer", ("pancreas", "fluid", "bile"), 0.4),
    ("abdomen", "liver_metastases", "liver_metastasis", ("liver", "blood"), 1.0),
    ("abdomen", "haemangioma", "haemangioma", ("liver", "blood"), 1.0),
    ("female_pelvis", "fibroid", "fibroid", UTERUS, 0.1),
    ("female_pelvis", "ovarian_cyst", "ovarian_cyst", ("ovary", "fluid"), 0.005),
    ("female_pelvis", "endometrial_cancer", "endometrial_cancer", UTERUS, 0.99),
]  # fmt: skip


@pytest.mark.parametrize(("anatomy", "disease", "name", "host", "least"), FOCAL)
def test_a_lesion_grows_in_its_host(anatomy, disease, name, host, least):
    healthy = body(anatomy, seed=2)
    small, large = (body(anatomy, disease, seed=2, severity=s) for s in (0.3, 0.9))
    assert 0 < 1.3 * ml(small, name) < ml(large, name)
    for layers in (small, large):
        lesion = mask(layers, name)
        assert mask(healthy, *host)[lesion].mean() >= least
        assert not mask(healthy, "background", "bone", "lung", "vertebral_marrow")[lesion].any()
    # One body goes through several slices.
    assert (mask(large, name).any((1, 2))).sum() >= 3


@pytest.mark.parametrize(
    ("anatomy", "disease"), sorted({f[:2] for f in FOCAL} | {("abdomen", "polycystic_kidneys")})
)
def test_a_seed_gives_one_patient(anatomy, disease):
    one, same, other = (render(pt.PatientSpec(anatomy, disease, s)) for s in (4, 4, 5))
    assert torch.equal(one.labels, same.labels) and torch.equal(one.t2_ms, same.t2_ms)
    assert one.record == same.record and one.record != other.record


def test_a_lesion_moves_with_its_organ():
    for disease, share in (("haemangioma", 1.0), ("renal_cyst", 0.75), ("pancreatic_cancer", 0.6)):
        spec = pt.PatientSpec("abdomen", disease, 3, severity=0.6)
        rest, full = (render(spec, phase=(b, 0.0)).record for b in (0.0, 1.0))
        moved = np.subtract(rest["centre_mm"], full["centre_mm"])
        assert moved == pytest.approx([0, 0, share * rest["breathing_mm"]], abs=1e-9), disease


def test_a_lesion_of_the_liver_keeps_to_the_liver_of_a_true_shape():
    for seed in range(4):
        spec = pt.PatientSpec(
            "abdomen", "liver_lesion", seed, severity=0.5, details=("true_shape",)
        )
        seen, before = (
            render(spec),
            render(pt.PatientSpec("abdomen", "healthy", seed, details=("true_shape",))),
        )
        where = seen.lesion > 0
        names = {before.label_names[i] for i in before.labels[where].unique().tolist()}
        assert int(where.sum()) > 50 and names <= {"liver", "blood"}
