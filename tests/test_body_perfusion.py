"""How organs and lesions of the abdomen and the pelvis take up contrast agent, against the order that a clinical series shows."""

import pytest
import torch
from _patient import render
from spectramr_io import body_perfusion as bp
from spectramr_io import patient_twin as pt
from spectramr_io.tissue_flow import CBF, PERFUSION, asl_pair, ivim_adc
from spectramr_io.tissue_micro import PERMEABILITY, tissue_concentration, uptake


def level(name: str, minutes: float) -> float:
    """mmol/L in a tissue after 0.1 mmol/kg."""
    return tissue_concentration(minutes, 0.1, *bp.PERMEABILITY[name])


def test_a_renal_cancer_enhances_early_and_washes_out():
    early, late = level("renal_cancer", 0.7), level("renal_cancer", 6.0)
    assert early > 1.4 * level("liver", 0.7)
    assert late < 0.85 * early
    assert late < 1.1 * level("liver", 6.0)


def test_a_haemangioma_fills_slowly():
    levels = [level("haemangioma", t) for t in (0.7, 3.0, 10.0)]
    assert levels == sorted(levels) and levels[2] > 2.5 * levels[0]
    assert levels[0] < level("liver", 0.7) and levels[2] > level("liver", 10.0)


@pytest.mark.parametrize(
    ("lesion", "host"),
    [("liver_metastasis", "liver"), ("pancreatic_cancer", "pancreas"), ("endometrial_cancer", "myometrium"),
     ("fibroid", "myometrium")],
)  # fmt: skip
def test_a_poor_supply_stays_below_the_tissue_around(lesion, host):
    assert all(level(lesion, t) < 0.95 * level(host, t) for t in (0.5, 1.0, 2.0))


def test_the_default_tables_hold_the_lesions_and_no_organ_of_an_earlier_patient():
    for table in (PERMEABILITY, PERFUSION, CBF):
        assert set(bp.LESIONS) <= set(table)
        assert not (set(bp.ORGANS) | set(bp.AVASCULAR)) & set(table)
    known = render(pt.PatientSpec("abdomen", "healthy", 1)).label_names
    assert set(bp.ORGANS) | set(bp.LESIONS) | set(bp.AVASCULAR) <= set(known)
    for v in (bp.ORGANS | bp.LESIONS).values():
        assert 0 < v.ve + v.vp < 1 and 0 < v.fraction < 0.3 and v.ktrans > 0 and v.flow > 0


def test_uptake_shortens_t1_in_a_cancer_and_leaves_a_cyst():
    spec = pt.PatientSpec(
        "abdomen", "renal_cancer", 2, severity=0.9, also=(pt.Disease("renal_cyst", severity=0.9),)
    )
    seen = {}
    for index in (-2, -1, 0, 1, 2):
        before = render(spec, slice_index=index)
        after = uptake(before, 1.0, permeability=bp.PERMEABILITY)
        for name in ("renal_cancer", "renal_cyst", "liver", "bile"):
            where = before.labels == before.label_names.index(name)
            if where.any():
                seen[name] = torch.median(after.t1_ms[where] / before.t1_ms[where]).item()
    assert seen["renal_cancer"] < seen["liver"] < 0.8
    assert seen["renal_cyst"] == seen["bile"] == 1.0


@pytest.mark.parametrize("anatomy", ["abdomen", "prostate", "female_pelvis"])
def test_the_tables_serve_whole_trunks_and_the_defaults_refuse_them(anatomy):
    # Uptake refuses the two pools of a fatty liver, whatever the table.
    diseases = {d for a, d, *_ in pt.list_patients() if a == anatomy and d != "fatty_liver"}
    for disease in sorted(diseases):
        maps = render(pt.PatientSpec(anatomy, disease, 2))
        uptake(maps, 1.0, permeability=bp.PERMEABILITY)
        ivim_adc(maps, 100.0, fraction=bp.PERFUSION)
        asl_pair(maps, cbf=bp.CBF)
        with pytest.raises(ValueError, match="uptake: .* no value for .*'marrow'"):
            uptake(maps, 1.0)
