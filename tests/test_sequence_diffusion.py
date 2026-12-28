"""Diffusion-weighted echo planar and stimulated echoes: the b-value as the reader and as an integration of the
gradients give it, and the signal against its closed form. SIMULATED data."""

import math

import numpy as np
import pytest
from _family_helpers import (
    FOV,
    GAMMA,
    T1,
    T2,
    N,
    centre,
    e,
    scan,
    times_of,
    tissue,
    written,
)
from spectramr_io.pulseq import read_pulseq
from spectramr_io.sequence_diffusion import STEAM_ORDERS
from spectramr_io.sequence_encoding import encode, played_kspace
from spectramr_io.sequence_pathway import pathway

ADC = 1.0e-3
PLANAR = {"te_ms": 70.0, "dwell_us": 10.0}
STEAM = {"tr_ms": 1500.0, "te_ms": 40.0, "tm_ms": 100.0, "dummies": 1}


@pytest.mark.parametrize("direction", [(1.0, 0.0, 0.0), (0.0, -2.0, 0.0), (1.0, 1.0, 1.0)])
def test_the_reader_finds_the_b_value_and_direction_asked_for(direction):
    text = written("diffusion_echo_planar", b_value=700.0, b_direction=direction, **PLANAR)
    event = read_pulseq(text.encode()).timeline()[0]
    assert event.b == pytest.approx(700.0, rel=1e-6)
    unit = np.array(direction) / np.linalg.norm(direction)
    along = np.linalg.eigh(event.b_tensor)[1][:, -1]
    assert abs(along @ unit) > 0.999  # the gradients of the image turn it a little


def test_the_files_of_a_series_share_their_timing_and_differ_in_the_lobes_alone():
    none, some, more = (
        written("diffusion_echo_planar", b_value=b, **PLANAR) for b in (0.0, 300.0, 900.0)
    )
    assert times_of(none) == times_of(some) == times_of(more)
    k = [encode(t).k for t in (none, some, more)]
    np.testing.assert_allclose(k[0], k[1], atol=1e-6)
    np.testing.assert_allclose(k[0], k[2], atol=1e-6)
    assert 0 < encode(none).b_value < 5


def test_the_planar_signal_decays_with_b():
    maps = tissue(adc=ADC)
    for b in (0.0, 800.0):
        code, signal = scan("diffusion_echo_planar", maps, b_value=b, **PLANAR)
        want = e(70.0, T2) * math.exp(-code.b_value * ADC)
        assert abs(centre(played_kspace(signal, code, (N, N), FOV)[0])) == pytest.approx(
            want, rel=2e-3
        )


def test_a_pathway_that_stays_transverse_is_that_of_the_timeline():
    text = written("diffusion_echo_planar", b_value=500.0, b_direction=(1, 2, 3), **PLANAR)
    seq = read_pulseq(text.encode())
    for event, way in zip(seq.timeline(), pathway(seq, (-1, 1)), strict=True):
        np.testing.assert_allclose(way["k"], event.k, atol=1e-6)
    central = N // 2  # the readout with the spin echo, where the timeline takes b
    assert pathway(seq, (-1, 1))[central]["b"] == pytest.approx(500.0, rel=1e-4)


def test_the_stimulated_echo_has_the_weighting_of_two_lobes_and_a_long_wait():
    text = written("steam", b_value=600.0, lobe_ms=8.0, **STEAM)
    code = encode(text, orders=STEAM_ORDERS)
    assert code.b_value == pytest.approx(600.0, rel=1e-6)
    # Stejskal and Tanner of the lobe played: b = 4 pi^2 g^2 d^2 (D - d / 3), ramps left out.
    seq = read_pulseq(text.encode())
    g = seq.gradients(1e-5, duration_s=0.05)[:, 0].max() * GAMMA
    delta, apart = 8.0e-3, (20.0 + 100.0) * 1e-3
    assert 4e-6 * math.pi**2 * (g * delta) ** 2 * (apart - delta / 3) == pytest.approx(
        600.0, rel=0.05
    )
    assert np.abs(code.k[:, 2]).max() < 1e-6


def test_the_stimulated_echo_is_half_the_magnetisation_with_t1_in_the_mixing_time():
    maps = tissue(adc=ADC)
    for tm, b in ((100.0, 0.0), (100.0, 500.0), (300.0, 0.0)):
        code, signal = scan(
            "steam", maps, orders=STEAM_ORDERS, **{**STEAM, "tm_ms": tm, "b_value": b}
        )
        assert code.te_ms == pytest.approx(40.0 + tm, abs=0.02)
        # What the second and third pulse leave along z starts the recovery after the third.
        ready = 1 - e(1500.0 - 20.0 - tm, T1)
        want = 0.5 * ready * e(tm, T1) * e(40.0, T2) * math.exp(-code.b_value * ADC)
        assert abs(centre(played_kspace(signal, code, (N, N), FOV)[0])) == pytest.approx(
            want, rel=5e-3
        )


@pytest.mark.parametrize(
    ("family", "options", "match"),
    [
        ("diffusion_echo_planar", {**PLANAR, "b_value": 20000.0}, "b_value"),
        ("diffusion_echo_planar", {**PLANAR, "b_value": 0.1}, "below"),
        ("diffusion_echo_planar", {**PLANAR, "b_value": -1.0}, "b_value"),
        ("diffusion_echo_planar", {**PLANAR, "b_direction": (0, 0, 0)}, "b_direction"),
        ("diffusion_echo_planar", {**PLANAR, "lobe_ms": 60.0}, "lobe_ms"),
        ("diffusion_echo_planar", {**PLANAR, "te_ms": 12.0}, "te_ms"),
        ("steam", {**STEAM, "tm_ms": 1.0}, "tm_ms"),
    ],
)
def test_refusals(family, options, match):
    with pytest.raises(ValueError, match=match):
        written(family, **options)


def test_orders_that_do_not_fit_the_pulses_are_refused():
    text = written("steam", **STEAM)
    with pytest.raises(ValueError, match="one per pulse"):
        encode(text, orders=(-1, 1))
    with pytest.raises(ValueError, match="begin transverse"):
        encode(text, orders=(0, 0, 1))
