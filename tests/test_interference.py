"""Tones, mains harmonics and spikes in the samples of a scan, by the clock of the scanner. SIMULATED data."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from _error_problems import blob_maps, gradient_lines
from _twin_helpers import image, sequence, uniform_maps
from spectramr_io.full_pulses import FullPulses
from spectramr_io.interference import Interference, InterferenceLine, Spikes, mains_lines
from spectramr_io.readout_clock import read_clock
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_twin import ScannerCondition, play, scan
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_encoding import encode, played_kspace
from spectramr_io.sequence_library import write_sequence
from test_scanner_closed import NZ, SLICE, N, layers, volume_gre

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
BASE = ScannerCondition(3.0, 2, coil_seed=2, snr0=0.05)
FOV = (224.0, 224.0)


def _with(*lines: InterferenceLine, spikes=None, seed=1, base=BASE):
    return replace(base, interference=Interference(seed, lines, spikes))


def _empty(n, os_pd=0.0):
    return uniform_maps(n, n, pd=os_pd)


def test_the_periodogram_of_a_line_is_its_strength_squared_times_the_samples():
    n, strength = 64, 1.7
    seq, hz = sequence(ny=8, nx=n), 5 / (n * 20e-6)
    maps = uniform_maps(8, n, pd=0.0)
    got = scan(seq, maps, _with(InterferenceLine(hz, strength)), noise_seed=None)
    power = np.abs(np.fft.fft(got.kspace.numpy(), norm="ortho")) ** 2
    mean = 2 * got.noise_std**2
    np.testing.assert_allclose(power.max(-1) / mean, strength**2 * n, rtol=1e-5)
    noisy = scan(seq, maps, _with(InterferenceLine(hz, strength)), noise_seed=3)
    white = scan(seq, maps, BASE, noise_seed=3)
    torch.testing.assert_close(
        noisy.kspace - white.kspace, got.kspace, atol=1e-3 * mean**0.5, rtol=0
    )
    assert noisy.reception["interference_rms"] == pytest.approx(mean**0.5)


def test_a_line_lies_in_the_image_where_its_clock_puts_it():
    """Along x at f over the bandwidth of a pixel, along y at what is left of f TR in turns."""
    n, tr = 32, 0.5
    pixel_hz = 1 / (n * 20e-6)
    for x, y in ((7, 5), (-9, -12), (3, 0)):
        hz = x * pixel_hz + 0.0
        # The nearest frequency that also advances by y / n turns from line to line.
        hz += (y / n - (hz * tr) % 1.0) / tr
        seq = sequence(ny=n, nx=n, tr_ms=tr * 1e3, te_ms=40.0)
        got = scan(seq, _empty(n), _with(InterferenceLine(hz, 1.0)), noise_seed=None)
        size = np.abs(image(got.kspace[0]))
        at = np.unravel_index(size.argmax(), size.shape)
        assert at == (n // 2 + y, n // 2 + x)
        # A line lasts for the scan: all of its energy is there but for the fraction of a pixel.
        assert size.max() ** 2 > 0.9 * (size**2).sum()


def test_a_drifting_or_switched_line_is_smeared_along_phase():
    n = 32
    seq = sequence(ny=n, nx=n, tr_ms=500.0, te_ms=40.0)

    def spread(line):
        size = np.abs(image(scan(seq, _empty(n), _with(line), noise_seed=None).kspace[0])) ** 2
        return size.sum(1).max() / size.sum()

    hz = 4 / (n * 20e-6)
    hz -= (hz * 0.5 % 1.0) / 0.5
    assert spread(InterferenceLine(hz, 1.0)) > 0.9
    assert spread(InterferenceLine(hz, 1.0, phase="shot")) < 0.4
    assert spread(InterferenceLine(hz, 1.0, drift_hz_per_s=0.3)) < 0.4


@pytest.mark.parametrize("offset_mm", [0.0, 18.0])
def test_a_tone_and_a_spin_of_one_frequency_turn_alike(offset_mm):
    """One cell at the isocentre, off resonance by f, against a tone of f: they differ by a constant in each readout,
    whatever the receiver does, and from line to line by the phases of the pulses and f times their distance."""
    hz, n = 900.0, N
    text = write_sequence(
        "gradient_echo", matrix=(n, n), fov_mm=FOV, slice_mm=5.0, tr_ms=100.0, te_ms=5.0,
        flip_deg=20.0, dummies=2, read_offset_mm=offset_mm,
    )  # fmt: skip
    seq = encode(text).sequence
    maps = uniform_maps(n, n, t1=50.0, t2=5.0, pd=0.0, adc=0.0)
    maps.pd[n, n] = 1.0  # a quarter of a voxel off the isocentre, whose phase is taken off below
    scanner = replace(BASE, n_coils=1, coil_seed=None, b0_hz=hz, b1_scale=1.0)
    more = {
        "matrix": (n, n),
        "noise_seed": None,
        "pulses": FullPulses(slice_bins=1, slice_extent=1.0),
    }
    out = play(seq, maps, scanner, **more)
    tone = play(seq, _empty(n), _with(InterferenceLine(hz, 1.0), base=scanner), **more).signal[0]
    where = -0.25 * FOV[0] / n * 1e-3
    k = out.k
    spin = out.signal[0].numpy() * np.exp(2j * np.pi * (k[:, 0] + k[:, 1]) * where)
    ratio = (spin / tone.numpy()).reshape(n, n)
    ratio /= np.abs(ratio)
    within = np.angle(ratio * ratio[:, :1].conj())
    assert np.abs(within).max() < 0.02
    clock = read_clock(seq, 3.0)
    assert np.ptp(clock.turns[:: len(clock.samples)]) > 0.1  # RF spoiling turns the receiver


def test_a_file_with_offset_pulses_is_read_too():
    text = write_sequence(
        "gradient_echo", matrix=(N, N), fov_mm=FOV, slice_mm=5.0, tr_ms=100.0, te_ms=5.0, flip_deg=20.0,
        slice_offset_mm=20.0,
    )  # fmt: skip
    clock = read_clock(encode(text).sequence, 3.0)
    assert np.isfinite(clock.turns).all() and (np.diff(clock.t_s) > 0).all()


def test_a_line_shows_on_both_sides_of_an_echo_planar_image():
    n = 32
    text = write_sequence(
        "echo_planar", matrix=(n, n), fov_mm=FOV, slice_mm=5.0, tr_ms=200.0, te_ms=40.0,
        flip_deg=90.0, dummies=0, dwell_us=20,
    )  # fmt: skip
    code = encode(text)
    line = InterferenceLine(6 / (n * 20e-6), 1.0)
    out = play(code.sequence, _empty(n), _with(line), matrix=(n, n), noise_seed=None)
    kspace, _ = played_kspace(out.signal, code, (n, n), FOV)
    columns = (np.abs(image(kspace[0])) ** 2).sum(0)
    # Every other line is read backwards, where the tone is of the other sign.
    assert set(np.argsort(columns)[-2:]) == {n // 2 - 6, n // 2 + 6}
    assert columns[[n // 2 - 6, n // 2 + 6]].sum() > 0.95 * columns.sum()


def test_mains_harmonics_and_the_coupling_of_the_coils():
    lines = mains_lines(2000.0, 0.8, mains_hz=60.0, harmonics=2, decay=0.25, coils=(1.0, 0.5j))
    assert [x.frequency_hz for x in lines] == [1880.0, 1940.0, 2000.0, 2060.0, 2120.0]
    np.testing.assert_allclose([x.strength for x in lines], [0.05, 0.2, 0.8, 0.2, 0.05])
    got = scan(sequence(), _empty(8), _with(*lines), noise_seed=None).kspace
    torch.testing.assert_close(got[1], 0.5j * got[0])


def test_spikes_come_at_their_rate_and_strength():
    seq = sequence(ny=64, nx=64)
    spikes = Spikes(per_second=400.0, strength=30.0)
    got = scan(seq, _empty(64), _with(spikes=spikes), noise_seed=None)
    hit = got.kspace[0].abs() > 0
    # 64 x 64 samples of 20 us at 400 / s: 32.8 on average.
    assert 10 < int(hit.sum()) < 60
    assert int(hit.sum()) == len(got.reception["spikes"])
    size = got.kspace[0].abs()[hit]
    assert size.numpy() == pytest.approx(30.0 * 2**0.5 * got.noise_std, rel=1e-5)
    assert int(hit.sum(1).max()) < 6
    again = scan(seq, _empty(64), _with(spikes=spikes, seed=2), noise_seed=None)
    assert not torch.equal(again.kspace, got.kspace)


@pytest.mark.parametrize("device", DEVICES)
def test_every_engine_adds_the_same_tone_to_its_samples(device):
    scanner = _with(InterferenceLine(4321.0, 2.0), spikes=Spikes(500.0, 9.0))
    grid = {"matrix": (NZ, N, N), "slab_mm": NZ * SLICE, "noise_seed": None}
    stack = layers(device)
    added = [
        run(volume_gre(), stack, scanner, **grid).signal
        - run(volume_gre(), stack, BASE, **grid).signal
        for run in (scan_volume, play_volume)
    ]
    size = float(added[0].abs().max())
    assert size > 0
    assert torch.allclose(*added, atol=1e-4 * size, rtol=0)
    some = scan_volume(volume_gre(), stack, scanner, lines=[5, 40], **grid).signal
    whole = scan_volume(volume_gre(), stack, scanner, **grid).signal.unflatten(1, (-1, N))
    assert torch.allclose(some, whole[:, [5, 40]].flatten(1), atol=1e-4 * size, rtol=0)
    if device == "cuda":
        host = scan_volume(volume_gre(), layers("cpu"), scanner, **grid).signal
        assert torch.allclose(host, whole.flatten(1).cpu(), atol=1e-4 * size, rtol=0)


def test_what_is_no_interference_is_refused():
    with pytest.raises(ValueError, match="outside the receive band"):
        scan(sequence(), _empty(8), _with(InterferenceLine(26000.0, 1.0)), noise_seed=None)
    with pytest.raises(ValueError, match="needs 2 factors"):
        scan(
            sequence(), _empty(8), _with(InterferenceLine(1.0, 1.0, coils=(1.0,))), noise_seed=None
        )
    with pytest.raises(ValueError, match="phase must be one of"):
        InterferenceLine(1.0, 1.0, phase="line")
    with pytest.raises(ValueError, match="strength"):
        InterferenceLine(1.0, -1.0)
    with pytest.raises(ValueError, match="per_second"):
        Spikes(-1.0, 1.0)
    with pytest.raises(ValueError, match="seed"):
        Interference(-1)
    with pytest.raises(TypeError, match="InterferenceLine"):
        Interference(1, lines=(3.0,))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="harmonics"):
        mains_lines(0.0, 1.0, harmonics=-1)
    assert blob_maps(8).pd.shape == (16, 16)
    assert len(gradient_lines(8).timeline()) == 8
