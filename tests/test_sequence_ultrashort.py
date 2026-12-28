"""Ultrashort and zero echo time: what is sampled when, the slice of a pair of half pulses, and gridded images.
SIMULATED data."""

import math

import numpy as np
import pytest
import torch
from _family_helpers import GAMMA, on_cuda, times_of, written
from spectramr_io import _native
from spectramr_io.pulseq import read_pulseq
from spectramr_io.sequence_encoding import encode
from test_sequence_noncartesian import GEOMETRY, N, error, gridded, phantom, played

UTE = {**GEOMETRY, "tr_ms": 10.0, "te_us": 50.0, "flip_deg": 10.0, "dummies": 3}
ZTE = {**GEOMETRY, "tr_ms": 2.0, "flip_deg": 2.0, "volume": False, "dwell_us": 20.0, "dummies": 10}


def slice_profile(text, number, z_m):
    """The small-angle slice profile of a pulse: the RF times the phase of the moment still to come."""
    seq, dt = read_pulseq(text.encode()), 1e-6
    p = _native.sequence_pulses(seq.native)[number]
    start = times_of(text)[number][0] + p["t_s"][0]
    rf = (p["re"] + 1j * p["im"]) * p["dt_s"]
    begin = math.floor(start / 1e-5) * 1e-5
    g = seq.gradients(dt, start_s=begin, duration_s=5e-3)[:, 2] * GAMMA
    k = np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2 * dt)])
    at = np.interp(start + p["t_s"] - p["t_s"][0] - begin, np.arange(len(k)) * dt, k)
    centre = np.interp(times_of(text)[number][0] - begin, np.arange(len(k)) * dt, k)
    return 360 * (rf[None] * np.exp(2j * np.pi * z_m[:, None] * (centre - at)[None])).sum(1)


def test_two_half_pulses_make_the_slice_of_the_whole_one():
    z = np.linspace(-15e-3, 15e-3, 121)
    ute = written("ultrashort_echo", **{**UTE, "dummies": 0})
    first, second = slice_profile(ute, 0, z), slice_profile(ute, 1, z)
    whole = slice_profile(
        written("gradient_echo", **GEOMETRY, tr_ms=20.0, te_ms=5.0, flip_deg=10.0, dummies=0), 0, z
    )
    np.testing.assert_allclose((first + second) / 2, whole, atol=0.15)
    assert abs(whole[60]) == pytest.approx(10.0, rel=0.02)
    # One alone is as wide as a slice with an imaginary part that falls slowly.
    assert abs(first.imag).max() > 2.0


def test_the_ramp_is_sampled_from_the_echo_time_on():
    code = encode(written("ultrashort_echo", **UTE))
    assert code.te_ms == pytest.approx(0.06, abs=1e-3)
    assert code.labels["SET"].tolist() == [0, 1] * (code.readouts // 2)
    per = len(code.k) // code.readouts
    away = np.linalg.norm(code.k[:per], axis=1) * 0.224
    steps = np.diff(away)
    assert away[0] < 0.07 and steps[0] < 0.6 * steps[-1]  # quadratic at first
    assert away[-1] == pytest.approx(N / 2, abs=1.0)
    np.testing.assert_allclose(code.k[:per], code.k[per : 2 * per], atol=1e-6)


def test_the_gridded_images_match_the_object():
    maps, truth = phantom(2)
    for family, options, most in (("ultrashort_echo", UTE, 0.08), ("zero_echo", ZTE, 0.05)):
        code, signal = played(written(family, **options), maps)
        assert error(gridded(code, signal), truth) < most, family


def test_the_gap_of_a_zero_echo_is_the_pulse_and_the_switch():
    for switch in (0.0, 20.0):
        code = encode(written("zero_echo", **{**ZTE, "switch_us": switch}))
        amp = 1.0 / (0.224 * 20e-6)
        pulse, block = 8.0, 10.0
        late = (
            pulse / 2 + (block - pulse) + math.ceil(max(switch - 2, 0) / 10) * 10 + 10.0
        )  # half a dwell
        nearest = np.linalg.norm(code.k, axis=1).min()
        assert nearest == pytest.approx(amp * late * 1e-6, rel=1e-3)
        assert code.te_ms * 1e3 == pytest.approx(late, abs=0.1)


def test_a_ball_of_spokes_covers_every_direction():
    text = written("zero_echo", **{**ZTE, "slice_mm": 224.0, "volume": True, "spokes": 400})
    code = encode(text)
    per = len(code.k) // code.readouts
    ends = code.k[per - 1 :: per]
    ends = ends / np.linalg.norm(ends, axis=1, keepdims=True)
    np.testing.assert_allclose(ends.T @ ends / len(ends), np.eye(3) / 3, atol=0.01)
    near = np.sort(np.arccos(np.clip(ends @ ends.T, -1, 1)), 1)[:, 1]
    even = math.sqrt(4 * math.pi / len(ends))
    assert 0.5 * even < near.min() and near.max() < 1.5 * even


@pytest.mark.parametrize(
    ("family", "options", "match"),
    [
        ("ultrashort_echo", {**UTE, "switch_us": 80.0}, "within the switch_us"),
        ("ultrashort_echo", {**UTE, "tr_ms": 1.0}, "tr_ms"),
        ("ultrashort_echo", {**UTE, "matrix": (N, 2 * N)}, "square"),
        ("zero_echo", {**ZTE, "volume": True}, "slice_mm"),
        ("zero_echo", {**ZTE, "pulse_us": 60}, "two dwells"),
        ("zero_echo", {**ZTE, "tr_ms": 0.1}, "tr_ms"),
        ("zero_echo", {**ZTE, "switch_us": 900.0}, "leaves no sample"),
        ("zero_echo", {**ZTE, "switch_us": -1.0}, "switch_us"),
    ],
)
def test_refusals(family, options, match):
    with pytest.raises(ValueError, match=match):
        written(family, **options)


def test_a_zero_echo_plays_no_slice_gradient_and_is_not_refused_over_one():
    thin = {**ZTE, "slice_mm": 1.0}
    with pytest.raises(ValueError, match="slice-select"):
        written("ultrashort_echo", **{**UTE, "slice_mm": 1.0})
    assert encode(written("zero_echo", **thin)).k.shape == encode(written("zero_echo", **ZTE)).k.shape


def test_designed_pulses_are_not_offered():
    with pytest.raises((TypeError, ValueError), match="slice_offset_mm"):
        written("zero_echo", **ZTE, slice_offset_mm=5.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_plays_them_as_the_cpu_does():
    maps, _ = phantom(1)
    moved = on_cuda(maps)
    for family, options in (("ultrashort_echo", UTE), ("zero_echo", ZTE)):
        text = written(family, **options)
        want, got = played(text, maps)[1], played(text, moved)[1].cpu()
        torch.testing.assert_close(got, want, atol=1e-4 * want.abs().max().item(), rtol=0.0)
