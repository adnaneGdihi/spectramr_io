"""IVIM against its two-exponential closed form through ``scan``, ASL against the consensus
formula that inverts it."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from _twin_helpers import sequence
from spectramr_io import lesion_insert as li
from spectramr_io import patient_twin as pt
from spectramr_io import tissue_flow as tf
from spectramr_io.first_pass import first_pass
from spectramr_io.patient_volume import render_volume
from spectramr_io.perfusion_kinetics import asl_series
from spectramr_io.scanner_twin import ScannerCondition, scan
from spectramr_io.tissue_micro import uptake
from spectramr_io.tissue_ops import tissue_mask


def brain(device="cpu"):
    return render(pt.PatientSpec("brain", "healthy", 3), device=device)


def test_the_apparent_adc_is_the_two_exponential_decay():
    maps, b = brain(), 200.0
    out = tf.ivim_adc(maps, b)
    grey = tissue_mask(maps, "cortical_grey")
    d = maps.adc[grey].double()
    want = 0.94 * torch.exp(-b * d) + 0.06 * math.exp(-b * 10e-3)
    torch.testing.assert_close(torch.exp(-b * out.adc[grey].double()), want, rtol=1e-5, atol=0)
    csf = tissue_mask(maps, "csf")
    assert torch.equal(out.adc[csf], maps.adc[csf])
    assert torch.equal(tf.ivim_adc(maps, b, fraction=0.0).adc, maps.adc)


def test_no_perfusion_is_todays_maps():
    maps = brain()
    assert tf.ivim(maps, fraction=0.0) is maps


def test_the_pools_add_to_the_tissue_and_blood_shares():
    maps = brain()
    pools = tf.ivim(maps, fraction=0.2)
    tissue, blood = pools.layers
    torch.testing.assert_close((tissue.pd + blood.pd) / 2, maps.pd)
    torch.testing.assert_close(blood.pd / 2, 0.2 * maps.pd)
    assert torch.equal(tissue.adc, maps.adc) and float(blood.adc.min()) == pytest.approx(10e-3)
    with pytest.raises(ValueError, match="pools of one slice"):
        li.insert_lesion(pools, maps.pd > 0, kind="ms_lesion")


@pytest.mark.parametrize("b", [0.0, 200.0, 800.0])
def test_scan_of_the_pools_is_the_ivim_signal(b):
    """A uniform object, so that the ratio of the two k-spaces is that of the signals."""
    maps = render(pt.PatientSpec("brain", "healthy", 0), matrix=8)
    ones = torch.ones_like(maps.pd)
    uniform = replace(maps, t1_ms=ones * 1000, t2_ms=ones * 80, pd=ones, adc=ones * 1e-3,
                      ppm=ones * 0)  # fmt: skip
    seq = sequence(b_value=b)
    unit = ScannerCondition(3.0, n_coils=1, coil_seed=None)
    plain = scan(seq, uniform, unit, noise_seed=None)
    mixed = scan(seq, tf.ivim(uniform, fraction=0.3), unit, noise_seed=None)
    f, d, star, b_seq = 0.3, 1e-3, 10e-3, plain.b_value
    want = ((1 - f) * math.exp(-b_seq * d) + f * math.exp(-b_seq * star)) / math.exp(-b_seq * d)
    ratio = mixed.kspace.abs().max() / plain.kspace.abs().max()
    assert float(ratio) == pytest.approx(want, rel=2e-3)


def test_asl_is_inverted_by_the_consensus_quantification():
    maps = brain()
    control, label = tf.asl_pair(maps, label_s=1.8, delay_s=2.0)
    grey = tissue_mask(maps, "cortical_grey")
    diff, m0 = (control.pd - label.pd)[grey].double(), maps.pd[grey].double()
    t1b = 1.65
    cbf = 6000 * 0.9 * diff * math.exp(2.0 / t1b) / (
        2 * 0.85 * t1b * m0 * (1 - math.exp(-1.8 / t1b)))  # fmt: skip
    torch.testing.assert_close(cbf, torch.full_like(cbf, 60.0), rtol=1e-4, atol=0)
    csf = tissue_mask(maps, "csf")
    assert torch.equal(label.pd[csf], maps.pd[csf]) and label.record["asl"]["image"] == "label"
    with pytest.raises(ValueError, match="blood T1"):
        tf.asl_pair(replace(maps, field_t=7.0))
    with pytest.raises(ValueError, match="label_s"):
        tf.asl_pair(maps, label_s=0.0)


def test_volumes_and_refusals():
    stack = render_volume(pt.PatientSpec("brain", "healthy", 0), matrix=32, fov_mm=224,
                          slices=3, slice_mm=4.0, field_t=3.0)  # fmt: skip
    control, _ = tf.asl_pair(stack)
    assert len(control) == 3 and len(tf.ivim_adc(stack, 100.0)) == 3
    with pytest.raises(ValueError, match="one slice"):
        tf.ivim(stack)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        tf.ivim(brain(), fraction=1.5)
    with pytest.raises(ValueError, match="b must be positive"):
        tf.ivim_adc(brain(), 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    a, b = brain(), brain("cuda")
    torch.testing.assert_close(tf.ivim_adc(a, 300.0).adc, tf.ivim_adc(b, 300.0).adc.cpu())
    torch.testing.assert_close(tf.asl_pair(a)[1].pd, tf.asl_pair(b)[1].pd.cpu())


@pytest.fixture(scope="module")
def abdomen():
    return render(pt.PatientSpec("abdomen", "healthy", 3))


@pytest.mark.parametrize(
    ("op", "call"),
    [
        ("uptake", lambda m: uptake(m, 5.0)),
        ("ivim", lambda m: tf.ivim_adc(m, 200.0)),
        ("asl_pair", tf.asl_pair),
        ("asl_series", asl_series),
        ("first_pass", lambda m: first_pass(m, [10.0])),
    ],
)
def test_a_tissue_without_a_value_is_refused_by_name(op, call, abdomen):
    call(brain())  # its fluids and fat have none
    with pytest.raises(ValueError, match=rf"^{op}: .* no value for .*'liver'"):
        call(abdomen)


def test_blood_in_a_vessel_needs_a_permeability():
    maps = brain()
    names = (*maps.label_names, "blood")
    labels = torch.where(tissue_mask(maps, "deep_grey"), len(names) - 1, maps.labels)
    with pytest.raises(ValueError, match=r"no value for \['blood'\]"):
        uptake(replace(maps, label_names=names, labels=labels.to(maps.labels.dtype)), 5.0)


def test_a_stated_zero_is_a_value(abdomen):
    rows = dict.fromkeys(abdomen.label_names, (0.0, 1.0, 0.0)) | {"liver": (0.1, 0.3, 0.05)}
    after = uptake(abdomen, 3.0, permeability=rows)
    liver = tissue_mask(abdomen, "liver")
    assert (after.t1_ms < abdomen.t1_ms)[liver].all()
    assert torch.equal(after.t1_ms[~liver], abdomen.t1_ms[~liver])


def test_a_bolus_needs_every_value_of_an_organ_and_leaks_with_them(abdomen):
    flows = dict.fromkeys(abdomen.label_names, 0.0) | {"liver": 100.0}
    given: Any = {"cbf": flows, "cbv": flows}
    with pytest.raises(ValueError, match=r"arrival_s has no value for \['liver'\]"):
        first_pass(abdomen, [40.0], **given)
    given["arrival_s"] = {"liver": 1.0}
    with pytest.raises(ValueError, match=r"permeability has no value for \['liver'\]"):
        first_pass(abdomen, [40.0], leakage=True, **given)
    given["permeability"] = {"liver": (0.1, 0.3, 0.05)}
    with pytest.raises(ValueError, match="needs leakage"):
        first_pass(abdomen, [40.0], **given)
    out = first_pass(abdomen, [40.0], leakage=True, **given)
    assert float(out.leaked_mmol_l["liver"][0]) > 0
