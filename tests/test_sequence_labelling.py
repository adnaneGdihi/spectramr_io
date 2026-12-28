"""The labelling families: what a stepped Bloch integration of moving spins finds after the label, and that tissue
at rest is the same in label and control. SIMULATED data."""

import math

import numpy as np
import pytest
import torch
from _family_helpers import FOV, SCANNER, N, bloch, scan, tissue, written
from spectramr_io.full_pulses import FullPulses
from spectramr_io.scanner_twin import play
from spectramr_io.sequence_encoding import encode, played_kspace
from spectramr_io.sequence_labelling import _CONDITIONS
from spectramr_io.sequence_pathway import pulse_times

IMAGE = {"te_ms": 25.0, "dwell_us": 8.0, "delay_ms": 50.0}
PLANE_M, LABEL_MS, SPEEDS = -0.09, 300.0, np.array([0.1, 0.2, 0.3])


def labelled(family, speeds=SPEEDS, at=(0.0, 0.0), start_m=None, **options):
    """Mz after the label of spins that cross the plane in the middle of it."""
    text = written(family, label_ms=LABEL_MS, **IMAGE, **options)
    begin = PLANE_M - speeds * LABEL_MS / 2e3 if start_m is None else start_m
    return bloch(text, begin, speeds, (LABEL_MS + 4) * 1e-3, plane_m=PLANE_M, at=at)[:, 2]


def test_blood_through_the_plane_is_inverted_and_in_the_control_it_is_not():
    label, control = (
        labelled("pseudo_continuous_labelling", condition=c) for c in ("label", "control")
    )
    assert label.max() < -0.85 and control.min() > 0.98
    # Blood that has not come to the plane keeps its magnetisation.
    below = labelled("pseudo_continuous_labelling", condition="label", start_m=np.full(3, -0.17))
    assert below[0] > 0.95


def test_the_vessel_code_labels_one_place_and_spares_the_other():
    code = {"labelled_mm": (-20.0, 10.0), "control_mm": (30.0, 10.0)}
    here = labelled("vessel_encoded_labelling", at=(-0.02, 0.01), **code)
    there = labelled("vessel_encoded_labelling", at=(0.03, 0.01), **code)
    assert here.max() < -0.85 and there.min() > 0.98
    # Exchanged, the two change their parts.
    other = {"labelled_mm": code["control_mm"], "control_mm": code["labelled_mm"]}
    assert labelled("vessel_encoded_labelling", at=(0.03, 0.01), **other).max() < -0.85


@pytest.mark.parametrize("axis", ["z", "x"])
def test_the_velocity_selective_label_is_a_cosine_of_the_velocity(axis):
    v = np.array([0.0, 0.005, 0.01, 0.02, 0.03])
    options = {"cutoff_cm_s": 2.0, "velocity_axis": axis, **IMAGE}
    if axis == "z":
        for condition, want in (("label", np.cos(np.pi * v / 0.02)), ("control", np.ones(5))):
            text = written("velocity_selective_labelling", condition=condition, **options)
            got = bloch(text, 0.01 + 0 * v, v, 20.6e-3)[:, 2]
            np.testing.assert_allclose(got, want, atol=0.01)
    else:
        # The integration moves spins along z alone, so these lobes must leave them all.
        text = written("velocity_selective_labelling", condition="label", **options)
        np.testing.assert_allclose(bloch(text, 0.01 + 0 * v, v, 20.6e-3)[:, 2], 1.0, atol=0.01)


def test_laminar_flow_faster_than_the_cut_off_is_saturated():
    # Speeds of a tube are spread evenly from 0 to their largest: the mean of cos is a sinc.
    text = written("velocity_selective_labelling", condition="label", **IMAGE)
    v = (np.arange(200) + 0.5) / 200 * 0.03
    assert bloch(text, 0 * v, v, 20.6e-3)[:, 2].mean() == pytest.approx(
        np.sinc(0.03 / 0.02), abs=0.01
    )


@pytest.mark.parametrize("family", ["pseudo_continuous_labelling", "velocity_selective_labelling"])
def test_label_and_control_have_the_same_timing_and_delay(family):
    more = {"label_ms": 20.0} if family.startswith("pseudo") else {}
    one, two = (written(family, condition=c, **more, **IMAGE) for c in _CONDITIONS)
    assert pulse_times(one) == pulse_times(two) and one != two
    times = pulse_times(one)
    excitation, last = times[-1][0], times[-2][0]
    # The delay starts at the end of the spoiler that follows the last pulse, 3 ms or a little more.
    assert 0.053 < excitation - last < 0.056
    assert encode(one).te_ms == pytest.approx(25.0, abs=0.02)


def test_tissue_at_rest_shows_no_label():
    """The two files differ in blood alone, which these players do not carry: the difference here is the error."""
    options = {"label_ms": 8.0, **IMAGE}
    signals = []
    for condition in _CONDITIONS:
        text = written("pseudo_continuous_labelling", condition=condition, **options)
        code = encode(text)
        out = play(
            code.sequence, tissue(), SCANNER, matrix=(N, N), noise_seed=None, pulses=FullPulses(),
        )  # fmt: skip
        signals.append(played_kspace(out.signal, code, (N, N), FOV)[0])
    assert float((signals[0] - signals[1]).abs().max() / signals[0].abs().max()) < 0.01


def test_the_velocity_label_costs_tissue_its_t2_decay_alone():
    options = {"condition": "label", **IMAGE}
    code, signal = scan("velocity_selective_labelling", **options)
    got = abs(complex(played_kspace(signal, code, (N, N), FOV)[0][0, N // 2, N // 2])) / N
    left = math.exp(-20.0 / 90.0)
    # From the tip-up to the excitation: the delay and the spoiler before it.
    times = pulse_times(written("velocity_selective_labelling", **options))
    ready = 1 + (left - 1) * math.exp(-(times[-1][0] - times[-2][0]) * 1e3 / 700.0)
    assert got == pytest.approx(ready * math.exp(-25.0 / 90.0), rel=0.02)


PCASL = {"condition": "label", "label_ms": 20.0, **IMAGE}


@pytest.mark.parametrize(
    ("family", "options", "match"),
    [
        ("pseudo_continuous_labelling", {**PCASL, "condition": "tag"}, "unknown condition 'tag'"),
        ("pseudo_continuous_labelling", {**PCASL, "label_spacing_us": 600}, "label_spacing_us"),
        ("pseudo_continuous_labelling", {**PCASL, "mean_grad_mt_m": 12.0}, "mean_grad_mt_m"),
        ("pseudo_continuous_labelling", {**PCASL, "label_pulse_us": 510}, "label_pulse_us"),
        ("pseudo_continuous_labelling", {**PCASL, "label_offset_mm": math.nan}, "label_offset_mm"),
        ("pseudo_continuous_labelling", {**PCASL, "balanced": 1}, "balanced"),
        (
            "vessel_encoded_labelling",
            {"labelled_mm": (0, 0), "control_mm": (0, 0), "label_ms": 20.0, **IMAGE},
            "two places",
        ),
        ("velocity_selective_labelling", {"condition": "label", "cutoff_cm_s": 0.0, **IMAGE}, "cutoff_cm_s"),
        ("velocity_selective_labelling", {"condition": "label", "cutoff_cm_s": 0.1, **IMAGE}, "cutoff_cm_s"),
        ("velocity_selective_labelling", {"condition": "label", "preparation_ms": 3.0, **IMAGE}, "preparation_ms"),
        ("velocity_selective_labelling", {"condition": "label", "velocity_axis": "r", **IMAGE}, "velocity_axis"),
    ],
)  # fmt: skip
def test_refusals(family, options, match):
    with pytest.raises(ValueError, match=match):
        written(family, **options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_plays_the_velocity_label_as_the_cpu_does():
    maps, moved = tissue(), tissue()
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
        object.__setattr__(moved, name, getattr(moved, name).cuda())
    want, got = (
        scan("velocity_selective_labelling", m, condition="label", **IMAGE)[1].cpu()
        for m in (maps, moved)
    )
    torch.testing.assert_close(got, want, atol=1e-4 * want.abs().max().item(), rtol=0.0)
