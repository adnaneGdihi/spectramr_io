"""Deep grey matter named by nucleus (``with_iron``) is perfused, takes part in BOLD and has no gap in any table of
tissues; blood has no perfusion. Without names every map is the one before."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from _patient import render
from spectramr_io import patient_twin as pt
from spectramr_io.blood_products import MAGNETIC, r2_prime_per_s
from spectramr_io.brain_iron import IRON_MG_KG, with_iron
from spectramr_io.first_pass import first_pass
from spectramr_io.functional_layout import physio_weight
from spectramr_io.functional_tissue import published_record, t2_prime_map
from spectramr_io.haemorrhage import insert_haemorrhage
from spectramr_io.perfusion_kinetics import asl_series
from spectramr_io.tissue_flow import asl_pair, ivim_adc
from spectramr_io.tissue_micro import diffusion_tensor
from spectramr_io.tissue_ops import NUCLEI, tissue_mask, with_nuclei

SPEC = pt.PatientSpec("brain", "healthy", 3)


@pytest.fixture(scope="module")
def heads():
    plain = render(SPEC)
    named = with_iron(plain)
    assert set(NUCLEI) == set(IRON_MG_KG)
    assert bool(tissue_mask(plain, "deep_grey").any())
    assert not bool(tissue_mask(named, "deep_grey").any())
    return plain, named


def test_a_nucleus_takes_the_row_of_deep_grey_unless_it_has_one():
    assert with_nuclei({"csf": 1.0}) == {"csf": 1.0}
    table = with_nuclei({"deep_grey": 2.0, "thalamus": 3.0})
    assert table == {
        "deep_grey": 2.0,
        "globus_pallidus": 2.0,
        "putamen": 2.0,
        "caudate": 2.0,
        "thalamus": 3.0,
    }


def test_perfusion_bold_and_tensors_do_not_see_the_names(heads):
    of = {
        "asl": lambda m: torch.stack([asl_series(m).cbf, asl_series(m).transit_s]),
        "asl own flow": lambda m: asl_series(m, cbf={"deep_grey": 40.0}).cbf,
        "asl pair": lambda m: asl_pair(m)[1].pd,
        "ivim": lambda m: ivim_adc(m, 200.0).adc,
        "first pass": lambda m: first_pass(m, [18.0]).series[0].t2_ms,
        "first pass truth": lambda m: first_pass(m, [18.0], cbf={"deep_grey": 40.0}).mtt_s,
        "physiology": physio_weight,
        "assumed R2'": lambda m: t2_prime_map(m),
        "tensor": lambda m: diffusion_tensor(m, 1),
    }
    for name, f in of.items():
        assert torch.equal(*(f(m) for m in heads)), name
    assert "thalamus" in asl_series(heads[1]).record["transit_s"]


def test_a_functional_series_takes_the_r2_prime_of_iron(heads):
    named = heads[1]
    t2p = t2_prime_map(named, table="published")
    for name in NUCLEI:
        want = r2_prime_per_s(name, named.record, 3.0)
        got = 1e3 / t2p[tissue_mask(named, name)]
        torch.testing.assert_close(got, torch.full_like(got, want), rtol=1e-5, atol=0)
        assert name in published_record([named])[0]


def test_blood_has_no_perfusion(heads):
    plain = heads[0]
    mask = tissue_mask(plain, "white_matter")
    mask[:, : mask.shape[1] // 3] = False
    bled = insert_haemorrhage(plain, mask, age_days=2.0)
    blood = tissue_mask(bled, *(n for n in MAGNETIC if n.startswith("haemorrhage")))
    assert bool(blood.any()) and float(asl_series(bled).cbf[blood].max()) == 0
    assert float(first_pass(bled, [18.0]).cbv[blood].max()) == 0
