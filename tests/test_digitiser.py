"""The converter of ``spectramr_io.digitiser`` and the slab of ``tissue_maps``, through ``scan``."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from _twin_helpers import image, sequence, uniform_maps
from spectramr_io.digitiser import Digitiser, digitise
from spectramr_io.scanner_twin import ScannerCondition, object_coils, play, scan
from spectramr_io.tissue_maps import TissueMaps, slab

UNIT = ScannerCondition(3.0, n_coils=1, coil_seed=None)
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _noise(n=200_000, std=1.0, device="cpu"):
    g = torch.Generator().manual_seed(0)
    return (torch.view_as_complex(torch.randn(n, 2, generator=g)) * std).to(device)


def _layer(pd=0.7, **kw):
    m = uniform_maps(8, 8, pd=pd, **kw)
    zeros = torch.zeros_like(m.pd)
    return TissueMaps(
        m.t1_ms, m.t2_ms, m.pd, m.adc, m.ppm, zeros.byte(), zeros, True, 3.0, m.fov_mm, 5.0, ("a",)
    )


@pytest.mark.parametrize("device", DEVICES)
def test_the_error_is_that_of_a_uniform_step(device):
    x = _noise(device=device)
    got, info = digitise(x, Digitiser(bits=10), 1.0)
    error = torch.view_as_real(got - x)
    assert float(error.abs().max()) <= 0.5 * float(info.lsb) * (1 + 1e-3)
    assert float(error.std()) == pytest.approx(float(info.lsb) / 12**0.5, rel=0.01)
    peak = float(torch.view_as_real(x).abs().max())
    assert float(info.full_scale) == pytest.approx(peak / 0.8, rel=1e-6)
    assert float(info.clipped) == 0


def test_oversampling_gains_half_a_bit_per_octave_only_where_noise_dithers():
    x = _noise()
    plain = digitise(x, Digitiser(bits=8), 1.0)[0]
    fast = digitise(x, Digitiser(bits=8, oversampling=16), 1.0)[0]
    assert float((plain - x).abs().std() / (fast - x).abs().std()) == pytest.approx(4, rel=0.02)
    quiet, info = digitise(x, Digitiser(bits=8, oversampling=16), 1e-6)
    assert torch.equal(quiet, plain) and float(info.noise_lsb) < 0.5


def test_oversampling_matches_the_average_of_separate_conversions():
    """The model against converting 64 noisy copies and averaging them."""
    m, signal, lsb = 64, 0.3, 1.0
    g = torch.Generator().manual_seed(1)
    for sigma, step in ((1.0, lsb / m**0.5), (0.02, lsb)):
        copies = signal + sigma * torch.randn(20_000, m, generator=g, dtype=torch.float64)
        error = (torch.round(copies) - copies).mean(1).square().mean().sqrt()
        rms = step / 12**0.5
        assert (error > 0.9 * rms) if sigma < 0.5 else float(error) == pytest.approx(rms, rel=0.03)


def test_too_much_gain_clips_and_says_so():
    seq, maps = sequence(ny=16, nx=16), uniform_maps(16, 16)
    exact = scan(seq, maps, UNIT, noise_seed=None)
    good, hot = (
        scan(seq, maps, replace(UNIT, digitiser=Digitiser(fill=f)), noise_seed=None)
        for f in (0.8, 2.0)
    )
    assert exact.digitised is None and float(good.digitised.clipped) == 0
    assert float(hot.digitised.clipped) > 0
    peak = float(torch.view_as_real(exact.kspace).abs().max())
    assert float(torch.view_as_real(hot.kspace).abs().max()) == pytest.approx(peak / 2, rel=1e-3)
    np.testing.assert_allclose(good.kspace, exact.kspace, atol=peak / 2**15)


def test_play_converts_with_the_noise_of_each_readout():
    seq, maps = sequence(ny=8, nx=8), uniform_maps(8, 8)
    scanner = replace(UNIT, digitiser=Digitiser(bits=6))
    out = play(seq, maps, scanner, matrix=(8, 8), noise_seed=1)
    parts = torch.view_as_real(out.signal).double() / float(out.digitised.lsb)
    assert float((parts - parts.round()).abs().max()) < 1e-3


@pytest.mark.parametrize("kw", [{"bits": 1}, {"bits": 16.0}, {"fill": 0}, {"oversampling": 0}])
def test_an_impossible_converter_is_refused(kw):
    with pytest.raises(ValueError, match=f"Digitiser.{next(iter(kw))}"):
        Digitiser(**kw)


@pytest.mark.parametrize("device", DEVICES)
def test_a_slab_adds_signals_and_not_maps(device):
    """Fluid in one of two layers: the signal is the mean of the two, its ADC is not."""
    move = lambda m: replace(  # noqa: E731
        m, **{n: getattr(m, n).to(device) for n in ("t1_ms", "t2_ms", "pd", "adc", "ppm")}
    )
    grey = move(_layer(pd=0.8, t1=1300, t2=100, adc=0.9e-3))
    fluid = move(_layer(pd=1.0, t1=4000, t2=1500, adc=3e-3))
    thick = slab([grey, fluid])
    signal = {}
    for b in (0.0, 1000.0):
        seq = sequence(b_value=b)
        a, c, both = (scan(seq, m, UNIT, noise_seed=None) for m in (grey, fluid, thick))
        np.testing.assert_allclose(both.kspace.cpu(), (a.kspace + c.kspace).cpu() / 2, rtol=1e-5)
        signal[b] = abs(image(both.kspace.cpu())[0, 4, 4]), both.b_value
    (s0, b0), (s1, b1) = signal[0.0], signal[1000.0]
    seen = np.log(s0 / s1) / (b1 - b0)
    weighted = float(thick.adc[4, 4])
    assert weighted == pytest.approx((0.8 * 0.9e-3 + 3e-3) / 1.8, rel=1e-5)
    assert 0.9e-3 < seen < 0.95 * weighted


def test_a_slab_has_the_noise_of_one_scan_and_one_layer_is_the_plain_scan():
    seq, layer = sequence(ny=8, nx=8), _layer()
    plain = scan(seq, layer, UNIT, noise_seed=5)
    np.testing.assert_allclose(
        scan(seq, slab([layer] * 3), UNIT, noise_seed=5).kspace, plain.kspace, atol=2e-6
    )
    with pytest.raises(ValueError, match="differ in slice_mm"):
        slab([layer, replace(layer, slice_mm=2.0)])
    kw = {"matrix": (8, 8), "noise_seed": 5}
    once, thrice = play(seq, layer, UNIT, **kw), play(seq, slab([layer] * 3), UNIT, **kw)
    np.testing.assert_allclose(thrice.signal, once.signal, atol=2e-6)
    assert (thrice.states, thrice.dropped) == (once.states, once.dropped)
    coarse = play(seq, slab([layer] * 3), replace(UNIT, digitiser=Digitiser(bits=6)), **kw)
    assert coarse.digitised is not None and len(np.unique(np.asarray(coarse.signal.real))) <= 64


def test_coils_drawn_once_stay_in_place_at_another_matrix():
    maps, drawn = uniform_maps(32, 32), replace(UNIT, n_coils=4, coil_seed=1)
    placed = replace(drawn, coil_seed=None, coil_maps=object_coils(drawn, maps, (32, 32)))
    fine = {
        n: scan(sequence(ny=32, nx=32), maps, c, noise_seed=None).kspace[:, 16, 16]
        for n, c in (("drawn", drawn), ("placed", placed))
    }
    coarse = scan(sequence(ny=16, nx=16), maps, placed, noise_seed=None).kspace[:, 8, 8]
    np.testing.assert_allclose(fine["placed"], fine["drawn"], rtol=1e-5)
    np.testing.assert_allclose(coarse * 2, fine["placed"], rtol=1e-5)
