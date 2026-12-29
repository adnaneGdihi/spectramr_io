"""The response of the receiver over its band: colour of the noise and shading of the signal. SIMULATED data."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from _error_problems import blob_maps, gradient_lines, volume_lines
from _twin_helpers import sequence, uniform_maps
from spectramr_io.readout_clock import read_clock
from spectramr_io.receive_band import _EXACT, ReceiveBand, coloured, received
from spectramr_io.scanner_closed import scan_flows, scan_volume
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.scanner_volume import play_volume
from test_scanner_closed import NZ, SLICE, layers, volume_gre

N, DWELL, LOW = 16, 25e-6, 0.047
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
BAND = ReceiveBand(coil_q=100.0, detuning_hz=4000.0, filter_hz=36000.0)
BASE = ScannerCondition(3.0, 2, coil_seed=2, snr0=0.05)


class _Reads:
    """Readouts of one length, as much of a clock as the band needs."""

    def __init__(self, count, n, dwell=DWELL):
        self.samples, self.dwell_s = np.full(count, n), np.full(count, dwell)


def _white(coils, samples, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.view_as_complex(torch.randn(coils, samples, 2, generator=g))


@pytest.mark.parametrize("device", DEVICES)
def test_the_spectrum_of_the_noise_is_the_closed_form(device):
    n, count = 64, 6000
    noise = coloured(_white(1, n * count).to(device), BAND, _Reads(count, n), LOW)
    rows = noise.cpu().numpy().reshape(count, n).astype(np.complex128)
    f = np.linspace(-0.5, 0.5, 33)[:-1] / DWELL
    t = np.arange(n) * DWELL
    # A Hann window: its leakage from the middle of the band to the edge is below the scatter.
    w = np.hanning(n + 2)[1:-1]
    power = (
        (np.abs((rows * w) @ np.exp(2j * np.pi * np.outer(t, f))) ** 2).mean(0) / (w**2).sum() / 2
    )
    want = np.abs(BAND.response(f, DWELL, LOW)) ** 2
    keep = np.abs(f) < 0.45 / DWELL
    np.testing.assert_allclose(power[keep], want[keep], atol=0.05 * want.max())
    # Off resonance to one side: a wrong sign of the frequency would put the peak on the other.
    assert f[power.argmax()] > 1000
    assert np.mean(np.abs(rows) ** 2) / 2 == pytest.approx(1.0, abs=0.01)


def test_neighbouring_samples_have_the_correlation_of_the_spectrum():
    n, count = 40, 20000
    rows = coloured(_white(1, n * count), BAND, _Reads(count, n), LOW).numpy().reshape(count, n)
    r = BAND.correlation(4, DWELL, LOW)
    for m in range(4):
        got = np.mean(rows[:, m:] * rows[:, : n - m].conj()) / 2
        assert abs(got - r[m]) < 6e-3
    # A Lorentzian line alone: the integral of exp(-2 pi i f m) / (1 + x^2) over the band, by quadrature.
    line = ReceiveBand(coil_q=100.0)
    x = 200.0 / (42.57747892e6 * LOW)
    f = (np.arange(200000) + 0.5) / 200000 / DWELL - 0.5 / DWELL
    s = 1 / (1 + (x * f) ** 2)
    want = (s * np.exp(-2j * np.pi * f * DWELL)).sum() / s.sum()
    assert line.correlation(2, DWELL, LOW)[1] == pytest.approx(want, abs=1e-4)
    assert 0.25 < want.real < 0.40


def test_a_long_readout_keeps_the_spectrum_beyond_the_exact_factor():
    n = 4 * _EXACT
    rows = coloured(_white(40, n), BAND, _Reads(1, n), LOW).numpy()
    r = BAND.correlation(3, DWELL, LOW)
    for part in (slice(_EXACT), slice(_EXACT - 20, _EXACT + 20), slice(2 * _EXACT, n)):
        y = rows[:, part]
        for m in range(3):
            got = np.mean(y[:, m:] * y[:, : y.shape[1] - m].conj()) / 2
            assert abs(got - r[m]) < 5 / math.sqrt(y.size) + 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_a_tone_passes_with_the_gain_and_the_phase_of_the_band(device):
    t = np.arange(256) * DWELL
    band = replace(BAND, signal=True)
    for f in (-15000.0, 0.0, 3000.0, 12500.0):
        tone = torch.from_numpy(np.exp(-2j * np.pi * f * t).astype(np.complex64))[None].to(device)
        got = received(tone, band, _Reads(1, 256), LOW)[0].cpu().numpy() / tone[0].cpu().numpy()
        middle = got[80:176].mean()
        assert abs(middle - complex(band.response(f, DWELL, LOW))) < 0.02 * abs(middle)
    assert received(tone, BAND, _Reads(1, 256), LOW) is tone


def test_a_coil_answers_after_the_signal_and_not_before():
    signal = torch.zeros(1, 128, dtype=torch.complex64)
    signal[0, 64] = 1.0
    got = received(signal, ReceiveBand(coil_q=300.0, signal=True), _Reads(1, 128), LOW)[0].abs() ** 2
    assert float(got[65:].sum()) > 5 * float(got[:64].sum())


def test_the_image_is_shaded_along_read_by_the_response():
    """A gradient along x gives the place x the frequency gamma G x."""
    maps = replace_pd(uniform_maps(4, 64), 0.7)
    maps.field_t = LOW
    seq = sequence(ny=4, nx=64, dwell_us=24.0)
    flat = ScannerCondition(LOW, 1, coil_seed=None)
    band = ReceiveBand(coil_q=60.0, detuning_hz=5000.0, signal=True)
    plain, shaded = (
        scan(seq, maps, s, noise_seed=None).kspace[0, 2].numpy()
        for s in (flat, replace(flat, receive_band=band))
    )
    x = np.arange(64) - 32
    back = np.exp(2j * np.pi * np.outer(x, x) / 64)
    ratio = (back @ shaded) / (back @ plain)
    want = band.response(x / 64 / 24e-6, 24e-6, LOW)
    inner = np.abs(x) < 28
    np.testing.assert_allclose(ratio[inner], want[inner], atol=0.03 * np.abs(want).max())


def replace_pd(maps, value):
    """A bar that fills most of the field of view along x, smooth at its ends."""
    w = maps.pd.shape[1]
    x = torch.linspace(-1, 1, w)
    maps.pd = (value * torch.sigmoid((0.92 - x.abs()) / 0.01)).expand(maps.pd.shape).contiguous()
    return maps


def _runs():
    maps, vol = blob_maps(N), {"matrix": (2, N, N), "slab_mm": 10.0}
    return {
        "scan": lambda s, seed: scan(sequence(ny=N, nx=N), maps, s, noise_seed=seed).kspace,
        "play": lambda s, seed: (
            play(gradient_lines(N), maps, s, matrix=(N, N), noise_seed=seed).signal
        ),
        "play_volume": lambda s, seed: (
            play_volume(volume_lines(2, N, 0.01), [maps] * 2, s, noise_seed=seed, **vol).signal
        ),
        "scan_volume": lambda s, seed: (
            scan_volume(
                volume_gre(), layers(), s, matrix=(NZ, N, N), slab_mm=NZ * SLICE, noise_seed=seed
            ).signal
        ),
    }


@pytest.mark.parametrize("engine", ["scan", "play", "play_volume", "scan_volume"])
def test_every_engine_colours_its_own_noise(engine):
    run, band = _runs()[engine], ReceiveBand(filter_hz=20000.0, filter_order=2)
    colour = replace(BASE, receive_band=band)
    quiet = run(BASE, None)
    white, got = ((run(s, 5) - quiet).flatten(1).unflatten(1, (-1, N)) for s in (BASE, colour))
    want = coloured(white.flatten(1), band, _Reads(white.shape[1], N, 20e-6), 3.0)
    assert torch.allclose(got.flatten(1), want, atol=2e-5 * float(want.abs().max()) + 1e-4)
    neighbours = (got[..., 1:] * got[..., :-1].conj()).mean() / (got.abs() ** 2).mean()
    assert float(neighbours.real) == pytest.approx(
        band.correlation(2, 20e-6, 3.0)[1].real, abs=0.12
    )
    assert torch.equal(run(colour, None), quiet)


def test_the_clock_reads_the_times_of_the_file():
    seq = sequence(ny=4, nx=N)
    clock = read_clock(seq, 3.0)
    events = seq.timeline()
    want = np.concatenate([e.sample_times_s for e in events])
    np.testing.assert_allclose(np.diff(clock.t_s), np.diff(want), atol=1e-9)
    np.testing.assert_array_equal(clock.excitation, np.arange(4) + 4)
    np.testing.assert_allclose(clock.dwell_s, 20e-6)
    assert clock.only([2]).t_s[0] == clock.t_s[2 * N]


@pytest.mark.parametrize(
    ("bad", "words"),
    [
        ({}, "coil_q, filter_hz"),
        ({"coil_q": -1.0}, "coil_q must be positive"),
        ({"filter_hz": 1e4, "detuning_hz": 10.0}, "needs a coil_q"),
        ({"filter_hz": 1e4, "filter_order": 0}, "filter_order"),
    ],
)
def test_a_band_that_is_none_is_refused(bad, words):
    with pytest.raises(ValueError, match=words):
        ReceiveBand(**bad)


def test_scans_that_leave_it_out_refuse_by_name():
    scanner = replace(BASE, receive_band=BAND)
    with pytest.raises(ValueError, match="receive_band: served by scan, play, play_volume"):
        scan_flows(
            volume_gre(), layers(), scanner, [None], [None], matrix=(NZ, N, N), slab_mm=NZ * SLICE,
        )  # fmt: skip
    with pytest.raises(TypeError, match="receive_band must be a ReceiveBand"):
        replace(BASE, receive_band=3.0)
