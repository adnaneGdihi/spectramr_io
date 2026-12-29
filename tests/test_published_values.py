"""The published set: what it changes, by how much, and that nothing changes without it."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import gpu, tissue_flow, tissue_micro
from spectramr_io import patient_twin as pt
from spectramr_io import published_values as pv
from spectramr_io.patient_volume import render_volume
from spectramr_io.tissue_maps import Slab
from spectramr_io.tissue_ops import MAP_NAMES, tissue_mask

DEVICES = ["cpu"] + (["cuda"] if gpu.available() and torch.cuda.is_available() else [])


def patient(anatomy, disease, device="cpu", cv=0.0, **spec):
    fov = 224.0 if anatomy == "brain" else 340.0
    return pt.render_patient(
        pt.PatientSpec(anatomy, disease, 1, tissue_cv=cv, **spec),
        matrix=128,
        fov_mm=fov,
        field_t=3.0,
        device=device,
    )


def mean(maps, name, tissue):
    return float(getattr(maps, name)[tissue_mask(maps, tissue)].mean())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("anatomy", "disease", "tissue", "name", "value"),
    [
        ("abdomen", "healthy", "spleen", "adc", 0.83e-3),
        ("abdomen", "healthy", "liver", "adc", 1.32e-3),
        ("abdomen", "healthy", "renal_cortex", "adc", 2.38e-3),
        ("heart", "healthy", "lung", "t1_ms", 1002.0),
        ("prostate", "healthy", "prostate_transition", "t1_ms", 1800.0),
        ("prostate", "healthy", "prostate_transition", "t2_ms", 65.0),
    ],
)
def test_a_tissue_takes_the_published_value(device, anatomy, disease, tissue, name, value):
    got = pv.with_published(patient(anatomy, disease, device))
    assert mean(got, name, tissue) == pytest.approx(value, rel=1e-5)
    assert getattr(got, name).device.type == device


@pytest.mark.parametrize(
    ("anatomy", "disease", "stage", "lesion", "host", "name", "ratio"),
    [
        ("brain", "tumour", None, "tumour_rim", "white_matter", "pd", 80.3 / 69.8),
        ("brain", "tumour", None, "oedema", "white_matter", "pd", 77.2 / 69.8),
        ("heart", "infarct", "chronic", "infarct", "myocardium", "t1_ms", 1206 / 1031),
        ("heart", "infarct", "acute", "infarct", "myocardium", "t2_ms", 56.7 / 43.4),
        ("heart", "infarct", "acute", "infarct_oedema", "myocardium", "t1_ms", 1133 / 915),
    ],
)
def test_a_lesion_takes_the_published_ratio(anatomy, disease, stage, lesion, host, name, ratio):
    got = pv.with_published(patient(anatomy, disease, stage=stage))
    assert mean(got, name, lesion) / mean(got, name, host) == pytest.approx(ratio, rel=1e-4)


def test_a_drawn_ratio_and_the_deviation_of_a_patient_stay():
    maps = patient("abdomen", "liver_lesion", cv=0.04)
    got = pv.with_published(maps)
    t1 = mean(got, "t1_ms", "liver_lesion") / mean(maps, "t1_ms", "liver_lesion")
    assert t1 == pytest.approx(1673 / 840 / 1.65, rel=1e-5)
    adc = [mean(got, "adc", t) / mean(maps, "adc", t) for t in ("liver", "liver_lesion")]
    assert adc[0] == pytest.approx(adc[1], rel=1e-5) and adc[0] == pytest.approx(
        1.32 / 1.2, rel=1e-5
    )
    # What has no measurement keeps its bits.
    fat = tissue_mask(maps, "fat")
    assert all(torch.equal(getattr(got, n)[fat], getattr(maps, n)[fat]) for n in MAP_NAMES)
    assert {r["tissue"] for r in got.record["published"]} >= {"spleen", "liver", "liver_lesion"}
    assert all(r["doi"].startswith("10.") for r in got.record["published"])


def test_a_volume_comes_back_as_slices():
    layers = render_volume(
        pt.PatientSpec("abdomen", "healthy", 1),
        matrix=64,
        fov_mm=340.0,
        slices=3,
        slice_mm=5.0,
        field_t=3.0,
    )
    got = pv.with_published(layers)
    assert len(got) == 3 and torch.equal(got[1].adc, pv.with_published(layers[1]).adc)


def test_the_tables_go_where_the_assumptions_are_used():
    maps = patient("brain", "tumour")
    for table, assumed in (("PERFUSION", tissue_flow.PERFUSION), ("CBF", tissue_flow.CBF),
                           ("PERMEABILITY", tissue_micro.PERMEABILITY), ("ANISOTROPY", tissue_micro.ANISOTROPY)):  # fmt: skip
        merged, found = getattr(pv, table), pv.FOUND[table]
        assert all(merged[k] == assumed[k] for k in assumed if k not in found)
        assert all(merged[k] == row[0] for k, row in found.items())
    rim = tissue_mask(maps, "tumour_rim")
    pools = tissue_flow.ivim(maps, fraction=pv.PERFUSION)
    assert isinstance(pools, Slab)
    blood = pools.layers[1].pd
    assert torch.allclose(blood[rim], 2 * 0.127 * maps.pd[rim])
    control, label = tissue_flow.asl_pair(maps, cbf=pv.CBF)
    grey = tissue_mask(maps, "cortical_grey")
    want = tissue_flow.asl_difference(50.0, 3.0, 1.8, 1.8)
    assert torch.allclose(
        (control.pd - label.pd)[grey] / maps.pd[grey], torch.tensor(want), rtol=1e-3
    )
    late = tissue_micro.uptake(maps, 5.0, permeability=pv.PERMEABILITY)
    assert mean(late, "t1_ms", "tumour_rim") > mean(
        tissue_micro.uptake(maps, 5.0), "t1_ms", "tumour_rim"
    )
    assert late.record["uptake"]["values"] == label.record["asl"]["values"] == "given"


def test_the_anisotropy_is_that_of_the_paper():
    maps = patient("heart", "healthy")
    tensor = tissue_micro.diffusion_tensor(maps, 0, anisotropy=pv.ANISOTROPY)
    d = torch.linalg.eigvalsh(tensor[tissue_mask(maps, "myocardium")][:50].double())
    away = d - d.mean(-1, keepdim=True)
    fa = (1.5 * away.square().sum(-1) / d.square().sum(-1)).sqrt()
    assert torch.allclose(fa, torch.tensor(0.36, dtype=fa.dtype), atol=1e-4)


def test_the_given_tables_change_nothing_by_default():
    maps = patient("brain", "tumour")
    assert torch.equal(
        tissue_micro.uptake(maps, 5.0).t1_ms,
        tissue_micro.uptake(maps, 5.0, permeability=tissue_micro.PERMEABILITY).t1_ms,
    )
    assert torch.equal(
        tissue_flow.asl_pair(maps)[1].pd, tissue_flow.asl_pair(maps, cbf=tissue_flow.CBF)[1].pd
    )
    assert torch.equal(
        tissue_micro.diffusion_tensor(maps, 0),
        tissue_micro.diffusion_tensor(maps, 0, anisotropy=tissue_micro.ANISOTROPY),
    )


def test_refusals():
    maps = patient("abdomen", "healthy")
    for make, match in (
        (lambda: pv.with_published(pv.with_published(maps)), "already"),
        (lambda: pv.with_published(replace(maps, field_t=1.5)), "3 T"),
        (lambda: pv.with_published(replace(maps, record={})), "render_patient"),
    ):
        with pytest.raises(ValueError, match=match):
            make()
