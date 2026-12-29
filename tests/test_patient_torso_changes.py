"""What a disease of the abdomen or the pelvis changes in the organs themselves, and who may have several."""

import numpy as np
import pytest
from _patient import render
from _torso import KIDNEY, body, mask, ml
from spectramr_io import patient_twin as pt


@pytest.mark.parametrize(
    ("anatomy", "disease", "names", "change"),
    [
        ("abdomen", "splenomegaly", ("spleen",), (1.8, 5.0)),
        ("abdomen", "cirrhosis", ("spleen",), (1.6, 4.0)),
        ("abdomen", "cirrhosis", ("liver", "cirrhotic_liver"), (0.55, 0.9)),
        ("abdomen", "polycystic_kidneys", (*KIDNEY, "renal_cyst"), (2.0, 6.0)),
        ("prostate", "benign_hyperplasia",
         ("prostate_peripheral", "prostate_transition", "prostate_hyperplasia"), (1.7, 5.0)),
    ],
)  # fmt: skip
def test_a_disease_changes_the_size_of_an_organ(anatomy, disease, names, change):
    before = ml(body(anatomy, seed=1), *names)
    after = [ml(body(anatomy, disease, seed=1, severity=s), *names) / before for s in (0.4, 1.0)]
    assert change[0] <= after[1] <= change[1]
    assert abs(after[0] - 1) < abs(after[1] - 1)


def test_ascites_comes_late_and_lies_in_the_belly():
    early, late = (body("abdomen", "cirrhosis", seed=1, severity=s) for s in (0.3, 1.0))
    assert ml(early, "ascites") == 0
    assert 500 < ml(late, "ascites") < 5000
    fluid = mask(late, "ascites")
    assert mask(body("abdomen", seed=1), "fat", "liver")[fluid].mean() > 0.9


def test_a_large_gland_lifts_the_bladder():
    low, high = (
        np.nonzero(mask(v, "urine").sum((1, 2)) > 60)[0][0]
        for v in (
            body("prostate", seed=1),
            body("prostate", "benign_hyperplasia", seed=1, severity=1.0),
        )
    )
    assert 4 * (high - low) >= 8


@pytest.mark.parametrize(
    "pair",
    [
        ("renal_cyst", "polycystic_kidneys"),
        ("hydronephrosis", "polycystic_kidneys"),
        ("cirrhosis", "splenomegaly"),
        ("cirrhosis", "fatty_liver"),
    ],
)
def test_pairs_without_a_meaning_are_refused_by_name(pair):
    for one, two in (pair, pair[::-1]):
        with pytest.raises(ValueError, match="do not go together") as said:
            render(pt.PatientSpec("abdomen", one, 1, also=(pt.Disease(two),)))
        assert all(name in str(said.value) for name in pair)


@pytest.mark.parametrize(
    ("anatomy", "names"),
    [
        ("abdomen", ("cirrhosis", "gallstones", "renal_cyst")),
        ("abdomen", ("liver_metastases", "pancreatic_cancer")),
        ("prostate", ("cancer", "benign_hyperplasia")),
        ("female_pelvis", ("fibroid", "endometrial_cancer", "ovarian_cyst")),
    ],
)
def test_several_diseases_share_a_patient(anatomy, names):
    also = tuple(pt.Disease(n, severity=0.7) for n in names[1:])
    layers = body(anatomy, names[0], seed=2, severity=0.7, also=also)
    found = dict.fromkeys(names, 0)
    for m in layers:
        for name, where in pt.disease_masks(m).items():
            found[name] += int(where.sum())
    assert all(found.values()), found
