"""Noise covariance, coil coupling, SNR above 3 T and the receiver's own errors. SIMULATED data."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from _error_problems import blob_maps, gradient_lines
from _twin_helpers import sequence, uniform_maps
from spectramr_io import _native
from spectramr_io.digitiser import Digitiser, digitise
from spectramr_io.full_pulses import FullPulses
from spectramr_io.reception import covariance_factor, refuse
from spectramr_io.scanner_twin import ScannerCondition, object_coils, play, scan
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import parsed_sequence

N = 16
COVARIANCE = [[1.2, [0.3, 0.2], 0.0], [[0.3, -0.2], 0.9, -0.25], [0.0, -0.25, 0.9]]
COUPLING = [[1.0, 0.1j, 0.0], [0.08, 1.0, -0.12], [0.0, 0.05, 1.0]]
BASE = ScannerCondition(3.0, 3, coil_seed=2, snr0=0.05)
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def _on(maps, device):
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
        setattr(maps, name, getattr(maps, name).to(device))
    return maps


def _samples(kind, scanner, seed, device="cpu"):
    if kind == "scan":
        return scan(
            sequence(ny=64, nx=64), _on(uniform_maps(64, 64), device), scanner, noise_seed=seed
        ).kspace
    maps = _on(blob_maps(N), device)
    return play(gradient_lines(N), maps, scanner, matrix=(N, N), noise_seed=seed).signal


@pytest.mark.parametrize("kind", ["scan", "play"])
def test_an_identity_covariance_gives_the_bits_of_the_white_noise(kind):
    unit = replace(BASE, noise_covariance=np.eye(3).tolist(), coil_coupling=np.eye(3).tolist())
    assert torch.equal(_samples(kind, unit, 5), _samples(kind, BASE, 5))


@pytest.mark.parametrize("device", DEVICES)
def test_the_sample_covariance_is_the_one_asked_for(device):
    scanner = replace(BASE, noise_covariance=COVARIANCE)
    quiet = _samples("scan", scanner, None, device)
    noise, level = [], None
    for seed in range(24):
        got = scan(
            sequence(ny=64, nx=64), _on(uniform_maps(64, 64), device), scanner, noise_seed=seed
        )
        noise.append((got.kspace - quiet).flatten(1))
        level = got.noise_std
    n = torch.cat(noise, 1).to(torch.complex128)
    got = (n @ n.mH / n.shape[1] / (2 * level**2)).cpu().numpy()
    factor = covariance_factor(COVARIANCE)
    # The standard error of an entry is at most 1.2 / sqrt(samples).
    np.testing.assert_allclose(got, factor @ factor.conj().T, atol=5 * 1.2 / n.shape[1] ** 0.5)


@pytest.mark.parametrize("kind", ["scan", "play"])
def test_coupling_mixes_signal_noise_and_maps_alike(kind):
    c = np.array(COUPLING)
    scanner = replace(BASE, coil_coupling=COUPLING, noise_covariance=COVARIANCE)
    plain = _samples(kind, replace(scanner, coil_coupling=None), 3).numpy()
    np.testing.assert_allclose(
        _samples(kind, scanner, 3).numpy(),
        np.tensordot(c, plain, 1),
        rtol=0,
        atol=1e-5 * abs(plain).max(),
    )
    maps = blob_maps(N)
    own = object_coils(BASE, maps, (N, N)).numpy()
    np.testing.assert_allclose(
        object_coils(scanner, maps, (N, N)).numpy(), np.tensordot(c, own, 1), atol=1e-6
    )


def test_a_file_of_some_lines_has_the_noise_of_those_lines():
    maps, scanner = uniform_maps(8, 8), replace(BASE, noise_covariance=COVARIANCE)
    full = scan(sequence(), maps, scanner, noise_seed=4)
    part = scan(sequence(lines=[5, 2]), maps, scanner, noise_seed=4)
    quiet = scan(sequence(), maps, scanner, noise_seed=None).kspace
    few = scan(sequence(lines=[5, 2]), maps, scanner, noise_seed=None).kspace
    np.testing.assert_allclose(
        (part.kspace - few).numpy(), (full.kspace - quiet)[:, [5, 2]].numpy(), atol=1e-4
    )
    assert full.reception["noise_covariance"][0][1] == 0.3 + 0.2j


@pytest.mark.parametrize(
    ("rows", "words"),
    [
        ([[1, 0], [0, 1]], "needs 3 rows"),
        ([[1, 0.5, 0], [0, 1, 0], [0, 0, 1]], "conjugate transpose"),
        ([[1, 2, 0], [2, 1, 0], [0, 0, 1]], "positive definite"),
        ([[2, 0, 0], [0, 2, 0], [0, 0, 2]], "mean diagonal"),
    ],
)
def test_a_covariance_that_is_none_is_refused(rows, words):
    with pytest.raises(ValueError, match=words):
        _samples("play", replace(BASE, noise_covariance=rows), 1)


def test_scans_that_leave_it_out_refuse_by_name():
    with pytest.raises(ValueError, match="square"):
        replace(BASE, coil_coupling=[[1, 0]])
    with pytest.raises(ValueError, match="noise_covariance: served by scan, play, play_volume"):
        refuse(replace(BASE, noise_covariance=COVARIANCE))


def _volume(scanner, seed, seq=None, device="cpu", **kw):
    maps = _on(blob_maps(N), device)
    return play_volume(
        seq or gradient_lines(N), [maps], scanner, matrix=(1, N, N), slab_mm=5.0, noise_seed=seed, **kw
    )  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("full", [False, True])
def test_a_played_volume_has_the_covariance_asked_for(full, device):
    kw, seq = {}, None
    if full:  # the offset of the readout comes ahead of the noise then
        kw = {"pulses": FullPulses()}
        seq = parsed_sequence(
            "gradient_echo", matrix=(N, N), fov_mm=(224.0, 224.0), slice_mm=5.0, tr_ms=20.0,
            te_ms=6.0, flip_deg=20.0, dummies=0, read_offset_mm=20.0,
        )  # fmt: skip
    unit = replace(BASE, noise_covariance=np.eye(3).tolist())
    plain = _volume(BASE, 5, seq, device, **kw)
    assert plain.reception is None
    if not full:
        assert torch.equal(_volume(unit, 5, seq, device).signal, plain.signal)
    scanner = replace(BASE, noise_covariance=COVARIANCE)
    quiet = _volume(scanner, None, seq, device, **kw)
    assert torch.equal(quiet.signal, _volume(BASE, None, seq, device, **kw).signal)
    noise = [_volume(scanner, s, seq, device, **kw).signal - quiet.signal for s in range(32)]
    level = torch.as_tensor(np.repeat(quiet.noise_std, quiet.samples), device=quiet.signal.device)
    n = torch.cat([v / level for v in noise], 1).to(torch.complex128)
    got = (n @ n.mH / n.shape[1] / 2).cpu().numpy()
    factor = covariance_factor(COVARIANCE)
    np.testing.assert_allclose(got, factor @ factor.conj().T, atol=5 * 1.2 / n.shape[1] ** 0.5)


@pytest.mark.parametrize("field", [0.05, 3.0, 7.0, 9.4])
def test_the_snr_exponent_acts_above_3_t_alone(field):
    maps = uniform_maps(8, 8, field_t=field)
    plain = ScannerCondition(field, 1, coil_seed=None)
    want, got = (
        scan(sequence(), maps, s, noise_seed=None).noise_std
        for s in (plain, replace(plain, snr_exponent=1.65))
    )
    if field <= 3:
        assert got == want
    else:
        three = scan(sequence(), uniform_maps(8, 8), replace(plain, field_t=3.0), noise_seed=None)
        assert three.noise_std / got == pytest.approx((field / 3) ** 1.65, rel=1e-6)
        assert want / got == pytest.approx(
            (field / 3) ** 1.65 / _native.scanner_snr_gain(field, 0.5), rel=1e-6
        )
    there = replace(plain, snr_exponent=1.65, snr0_field_t=field)
    level = scan(sequence(), maps, there, noise_seed=None).noise_std
    assert level * _native.scanner_snr_gain(3.0, 0.5) == pytest.approx(
        scan(sequence(), uniform_maps(8, 8), replace(plain, field_t=3.0), noise_seed=None).noise_std, rel=1e-6
    )  # fmt: skip


def _tone(n=4096, turns=37, device="cpu"):
    t = torch.arange(n, dtype=torch.float64) / n
    return (
        torch.complex(torch.cos(2 * math.pi * turns * t), torch.zeros(n, dtype=torch.float64))
        .to(torch.complex64)[None]
        .to(device)
    )


@pytest.mark.parametrize("device", DEVICES)
def test_the_cubic_term_makes_the_third_harmonic_of_a_tone(device):
    got, info = digitise(_tone(device=device), Digitiser(bits=24, fill=0.5, cubic=0.02), 0.0)
    line = torch.fft.rfft(got[0].real.double()).abs()
    # cos^3 = (3 cos + cos 3) / 4, of an amplitude at half of the full scale.
    want = 0.02 * 0.25 / 4
    assert float(line[3 * 37] / line[37]) == pytest.approx(want / (1 + 3 * want), rel=1e-3)
    assert float(info.clipped) == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("gain", ["common", "per_coil"])
@pytest.mark.parametrize("cubic", [-1 / 3, 1 / 3])
def test_an_input_beyond_the_full_scale_saturates_and_does_not_fold_back(cubic, gain, device):
    ramp = torch.linspace(-1, 1, 2001, device=device)
    x = torch.complex(torch.stack([ramp, 0.5 * ramp]), torch.zeros(2, 2001, device=device))
    got, info = digitise(x, Digitiser(bits=16, fill=1.7, cubic=cubic, gain=gain), 0.0)
    assert bool((got.real.diff(dim=1) >= 0).all())
    full = info.full_scale.expand(2)
    top = torch.clamp(1 + torch.tensor(cubic), max=1.0) * full[0]
    assert float(got.real[0, -1]) == pytest.approx(float(top), abs=1.01 * float(info.lsb.max()))
    # Of each component that holds the ramp the part above 1 / 1.7 of its peak is beyond, and more if it is raised.
    coils = 1 if gain == "common" else 2
    assert float(info.clipped) >= coils * (1 - 1 / 1.7) / 4 - 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_clock_jitter_is_a_common_phase_of_the_size_of_the_carrier(device):
    x = torch.ones((2, 100_000), dtype=torch.complex64, device=device)
    d = Digitiser(bits=24, clock_jitter_ps=5.0, carrier_mhz=127.7, jitter_seed=3, oversampling=4)
    got, _ = digitise(x, d, 0.0)
    phase = got.angle()
    assert torch.allclose(phase[0], phase[1], rtol=0, atol=1e-6)
    assert float(phase[0].std()) == pytest.approx(2 * math.pi * 127.7e6 * 5e-12 / 2, rel=0.02)
    assert torch.equal(digitise(x, d, 0.0)[0], got)


def test_a_gain_per_coil_gives_a_weak_coil_its_own_step():
    x = _tone() * torch.tensor([[1.0], [1e-3]])
    common, _ = digitise(x, Digitiser(bits=8), 0.0)
    own, info = digitise(x, Digitiser(bits=8, gain="per_coil"), 0.0)
    assert info.lsb.shape == (2,) and float(info.lsb[1] / info.lsb[0]) == pytest.approx(
        1e-3, rel=1e-5
    )
    assert float(common[1].abs().max()) == 0 and torch.equal(common[0], own[0])
    assert float((own[1] - x[1]).abs().max()) <= 0.5 * float(info.lsb[1]) * 1.001
    left, _ = digitise(x, Digitiser(bits=8, gain="per_coil", coil_gain=(1.0, 0.9j)), 0.0)
    assert torch.allclose(left[1], own[1] * 0.9j)


@pytest.mark.parametrize("extra", [{}, {"noise_covariance": COVARIANCE}])
def test_the_receiver_runs_after_the_noise_of_a_scan(extra):
    converter = Digitiser(bits=12, gain="per_coil")
    scanner = replace(BASE, digitiser=converter, **extra)
    for kind in ("scan", "play"):
        exact = _samples(kind, replace(scanner, digitiser=None), 5)
        want, _ = digitise(exact, converter, 0.0)
        assert torch.equal(_samples(kind, scanner, 5), want) or extra
        assert float((_samples(kind, scanner, 5) - exact).abs().max()) > 0


@pytest.mark.parametrize(
    "bad",
    [
        {"gain": "auto"},
        {"cubic": 0.5},
        {"coil_gain": (0.0,)},
        {"clock_jitter_ps": 1.0},
        {"clock_jitter_ps": -1.0},
    ],
)
def test_a_receiver_that_has_no_meaning_is_refused(bad):
    with pytest.raises(ValueError, match="Digitiser"):
        Digitiser(**bad)
