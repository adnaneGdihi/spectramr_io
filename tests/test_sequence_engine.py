"""The sequence engine from ``.seq`` files of several families. SIMULATED data."""

import dataclasses
import math

import numpy as np
import pytest
import torch
from _sequence_helpers import Builder, echo_planar, fast_spin_echo, gradient_echo
from _twin_helpers import image, sequence, uniform_maps
from spectramr_io.scanner_twin import ScannerCondition, play, scan

N = 16
HEAD = ScannerCondition(3.0, 1, coil_seed=None)


def lines(out, n=N):
    """Single-coil samples as ``(readout, n)``."""
    return out.signal[0].numpy().reshape(-1, n)


def run(seq, maps, scanner=HEAD, **kw):
    return play(seq, maps, scanner, matrix=(N, N), noise_seed=None, **kw)


def test_play_reproduces_the_closed_form_spin_echo():
    seq = sequence(ny=N, nx=N, dummies=1)
    rng = np.random.default_rng(0)
    maps = uniform_maps(N, N)
    for name, lo, hi in (("t1_ms", 400, 1500), ("t2_ms", 40, 120), ("pd", 0, 1), ("ppm", -3.5, 0)):
        noise = rng.uniform(lo, hi, maps.pd.shape).astype(np.float32)
        setattr(maps, name, torch.from_numpy(noise))
    scanner = ScannerCondition(3.0, 3, coil_seed=1, b0_hz=20.0)
    want = scan(seq, maps, scanner, noise_seed=None, method="direct").kspace
    got = run(seq, maps, scanner).signal.reshape(3, N, N)
    turn = torch.vdot(got.flatten(), want.flatten())
    got = got * (turn / turn.abs())
    assert float((got - want).abs().max()) < 2e-3 * float(want.abs().max())


@pytest.mark.parametrize("flip", [10.0, 40.0])
def test_a_spoiled_gradient_echo_reaches_the_ernst_steady_state(flip):
    tr, te, t1, t2 = 12e-3, 4e-3, 300.0, 30.0
    seq = gradient_echo(N, flip=flip, tr=12000, te=4000, dummies=150)
    out = run(seq, uniform_maps(N, N, t1=t1, t2=t2, pd=1.0, adc=0.0))
    peak = lines(out)[N // 2, N // 2] / N
    e1 = math.exp(-tr / t1 * 1e3)
    a = math.radians(flip)
    ernst = math.sin(a) * (1 - e1) / (1 - math.cos(a) * e1) * math.exp(-te / t2 * 1e3)
    # The echo is refocused by the receiver phase; RF spoiling is ideal to a few percent.
    assert abs(abs(peak) / ernst - 1) < 0.06, (abs(peak), ernst)


def test_a_fast_spin_echo_file_gives_the_object_and_flair_nulls_fluid():
    maps = uniform_maps(N, N, t1=1000.0, t2=1e6, pd=1.0, adc=0.0)
    maps.pd[:, :N] = 0.0  # the left half: two cells a pixel
    seq, rows = fast_spin_echo(N, etl=4, esp=10000, tr=6000000)
    k = np.zeros((N, N), np.complex64)
    k[rows] = lines(run(seq, maps))
    got = abs(image(k))
    want = torch.nn.functional.avg_pool2d(maps.pd[None, None], 2)[0, 0].numpy()
    # Columns away from the edge, where the band limit rings.
    assert np.allclose(got[:, 10:14], want[:, 10:14] * (1 - math.exp(-6.0)), atol=0.12)
    assert got[:, 2:6].max() < 0.12
    ti = 1000e3 * math.log(2 / (1 + math.exp(-9.0)))
    plain, null = (
        abs(lines(run(fast_spin_echo(N, etl=4, esp=10000, tr=9000000, inversion_ti=t)[0], maps)))
        for t in (None, round(ti / 10) * 10)
    )
    assert null[0, N // 2] < 0.02 * plain[0, N // 2]


def test_echo_planar_ghosts_only_with_off_resonance():
    seq = echo_planar(N, te=30000)
    maps = uniform_maps(N, N, t2=1e5, pd=1.0, adc=0.0)
    maps.pd[:8] = maps.pd[-8:] = 0.0

    def played(hz):
        k = lines(run(seq, maps, dataclasses.replace(HEAD, b0_hz=hz))).copy()
        k[1::2] = k[1::2, ::-1]
        return abs(image(k)).mean(1)

    centre = lambda p: (p * np.arange(N)).sum() / p.sum()  # noqa: E731
    still, moved = played(0.0), played(60.0)
    # One line lasts 660 us, so 60 Hz moves the object by 60 * 660e-6 * 16 pixels.
    assert abs(abs(centre(moved) - centre(still)) - 60 * 660e-6 * N) < 0.15


def test_t2_prime_costs_a_gradient_echo_and_not_a_spin_echo():
    maps = uniform_maps(N, N, t2=80.0, pd=1.0, adc=0.0)
    prime = torch.full_like(maps.pd, 20.0)
    gre = gradient_echo(N, flip=90.0, tr=500000, te=10000)
    se, _ = fast_spin_echo(N, etl=1, esp=20000, tr=500000)
    at = lambda s, **kw: abs(lines(run(s, maps, **kw))[N // 2 if s is gre else 0, N // 2])  # noqa: E731
    assert at(gre, t2_prime_ms=prime) / at(gre) == pytest.approx(math.exp(-0.5), rel=1e-3)
    assert at(se, t2_prime_ms=prime) / at(se) == pytest.approx(1.0, abs=2e-3)


def test_concomitant_fields_matter_at_low_field_only():
    def change(field_t, axis="z"):
        maps = uniform_maps(N, N, adc=0.0, field_t=field_t)
        seq = gradient_echo(N, flip=90.0, tr=500000, te=10000)
        off = ScannerCondition(field_t, 1, coil_seed=None, b0_axis=axis)
        on = dataclasses.replace(off, concomitant=True)
        a, b = (run(seq, maps, s, offset_mm=60.0).signal for s in (off, on))
        return float((a - b).norm() / a.norm())

    # The phase is G^2 r^2 / 2 B0, small enough here for the error to follow it.
    assert change(3.0) < 0.002 and change(0.064) > 0.03
    assert change(0.064) / change(3.0) == pytest.approx(3.0 / 0.064, rel=0.05)
    # The direction of B0 decides which gradients carry them.
    assert abs(change(0.064, "x") / change(0.064, "z") - 1) > 0.2


def test_noise_has_the_stated_level_and_is_seeded():
    seq = gradient_echo(N, flip=90.0, tr=20000, te=10000)
    maps = uniform_maps(N, N, pd=0.0)
    scanner = ScannerCondition(3.0, 8, coil_seed=0)
    draw = lambda s: play(seq, maps, scanner, matrix=(N, N), noise_seed=s)  # noqa: E731
    a, b = draw(1), draw(1)
    assert torch.equal(a.signal, b.signal) and not torch.equal(a.signal, draw(2).signal)
    assert float(a.signal.real.std()) == pytest.approx(a.noise_std[0], rel=0.05)
    se = scan(sequence(ny=N, nx=N), maps, scanner, noise_seed=None)
    assert a.noise_std[0] == pytest.approx(se.noise_std, rel=1e-6)


def test_what_a_point_rotation_cannot_stand_for_is_refused():
    maps = uniform_maps(N, N)
    b = Builder()
    b.pulse(90.0, hz=-440.0)
    b.read(N, 20, 0.224)
    with pytest.raises(ValueError, match="frequency offset"):
        run(b.sequence(), maps)
    good = gradient_echo(N, flip=90.0, tr=20000, te=10000)
    with pytest.raises(ValueError, match="matrix"):
        play(good, maps, HEAD, matrix=(N, N + 1), noise_seed=None)
    with pytest.raises(ValueError, match="b0_axis"):
        run(good, maps, dataclasses.replace(HEAD, b0_axis="w"))
    with pytest.raises(ValueError, match="use play"):
        scan(
            sequence(ny=N, nx=N), maps, dataclasses.replace(HEAD, concomitant=True), noise_seed=None
        )
    unknown = dataclasses.replace(maps, adc_known=False)
    with pytest.raises(ValueError, match="needs an ADC map"):
        run(sequence(ny=N, nx=N, b_value=1000.0), unknown)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("family", ["gre", "fse", "epi"])
def test_cuda_plays_what_the_cpu_plays(family):
    from spectramr_io import gpu

    if not gpu.available():
        pytest.skip("spectramr_io was built without --features cuda")
    seq = {
        "gre": lambda: gradient_echo(N, flip=20.0, tr=20000, te=5000, dummies=4),
        "fse": lambda: fast_spin_echo(N, etl=4, esp=10000, tr=500000, refocus=140.0)[0],
        "epi": lambda: echo_planar(N, te=30000),
    }[family]()
    maps = uniform_maps(N, N, ppm=-1.0)
    maps.pd[:5] = 0.0
    prime = torch.full_like(maps.pd, 50.0)
    scanner = ScannerCondition(3.0, 3, coil_seed=2, b0_hz=15.0, b1_scale=0.9, concomitant=True)
    kw = {"matrix": (N, N), "noise_seed": 4, "offset_mm": 30.0}
    host = play(seq, maps, scanner, t2_prime_ms=prime, **kw)
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
        setattr(maps, name, getattr(maps, name).cuda())
    dev = play(seq, maps, scanner, t2_prime_ms=prime.cuda(), **kw)
    assert dev.signal.is_cuda
    worst = float((dev.signal.cpu() - host.signal).abs().max())
    assert worst < 2e-5 * float(host.signal.abs().max())
