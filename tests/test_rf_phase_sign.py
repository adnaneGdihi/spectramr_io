"""Which way the phase of an RF pulse and of a readout counts, against dM/dt = M x B stepped spin by spin.

A proton precesses clockwise, so a higher frequency is a falling phase of the transverse magnetisation, and so is a
higher frequency, or a growing phase, of the RF field. Hard and full pulses both play the phases of a file so.
"""

import dataclasses

import numpy as np
import pytest
import torch
from _moving_spins import STEP
from _pulse_helpers import N, maps, on_cuda
from _sequence_helpers import CRUSH, PULSE, RAMP, Builder
from spectramr_io import _native, gpu
from spectramr_io.full_pulses import FullPulses
from spectramr_io.scanner_twin import ScannerCondition, play

SCANNER = ScannerCondition(1.5, n_coils=1, coil_seed=None)
T1, T2, FOV = 0.8, 0.08, 0.16
FLIP, TR, COUNT = 20.0, 20000, 12


def phase_of(i, step):
    return (step * i * (i + 1) / 2) % 360.0


def echoes(step, pulse_hz=0.0):
    """Unencoded gradient echoes whose RF and ADC phase grow quadratically; only the last is read."""
    b = Builder()
    for i in range(COUNT):
        b.pulse(FLIP, phase_of(i, step), "e", hz=pulse_hz)
        b.grad(1000, x=-0.5 * (N + 10) / FOV)
        b.wait(2000)
        b.read(N, 10, FOV, phase=phase_of(i, step), sampled=i == COUNT - 1)
        b.grad(1000, z=CRUSH)
        b.wait(TR - PULSE - 4000 - N * 10 - 2 * RAMP)
    return b.sequence()


def turned(m, axis, angle):
    """Right-handed turns of ``m`` ``(n, 3)`` about ``axis`` ``(n, 3)`` by ``angle`` ``(n,)``."""
    size = np.linalg.norm(axis, axis=1, keepdims=True)
    k = axis / np.where(size > 0, size, 1.0)
    c, s = np.cos(angle * size[:, 0])[:, None], np.sin(angle * size[:, 0])[:, None]
    return m * c + np.cross(k, m) * s + k * (k * m).sum(1, keepdims=True) * (1 - c)


def physical(seq, step, *, spin_hz=0.0, pulse_hz=0.0, n=1200):
    """The samples of a point at the origin of the plane, over a slice of ``n`` places, by dM/dt = 2 pi M x B in Hz, in
    the frame of the carrier. The receiver multiplies the signal with the phase that the carrier of the ADC has."""
    z = ((np.arange(n) + 0.5) / n - 0.5) * 5e-3
    m, out = np.tile([0.0, 0.0, 1.0], (n, 1)), []
    relax = lambda m, t: np.stack(  # noqa: E731
        [m[:, 0] * np.exp(-t / T2), m[:, 1] * np.exp(-t / T2), 1 + (m[:, 2] - 1) * np.exp(-t / T1)],
        1,
    )
    amplitude, parts = FLIP / 360.0 / (PULSE * 1e-6), 20
    for i in range(COUNT):
        start, phase = i * TR * 1e-6, np.radians(phase_of(i, step))
        for j in range(parts):  # the RF field cos(w t + phase) turns clockwise with its phase
            dt = PULSE * 1e-6 / parts
            now = phase + 2 * np.pi * pulse_hz * (j + 0.5) * dt
            field = np.tile([amplitude * np.cos(-now), amplitude * np.sin(-now), spin_hz], (n, 1))
            m = turned(m, field, np.full(n, -2 * np.pi * dt))
        m = relax(m, 0.5 * PULSE * 1e-6)
        begin = start + PULSE * 1e-6
        steps = round((TR - PULSE) * 1e-6 / STEP)
        g = seq.native.gradients(begin + 0.5 * STEP, STEP, steps)[:, 2]
        wait = (3000 + RAMP) * 1e-6
        sampled = (
            [round((wait + (s + 0.5) * 1e-5) / STEP) for s in range(N)] if i == COUNT - 1 else []
        )
        turns = np.concatenate([[0.0], np.cumsum(g * STEP)])
        for at in sampled:
            t = at * STEP
            angle = -2 * np.pi * (turns[at] * z + spin_hz * t)
            xy = ((m[:, 0] + 1j * m[:, 1]) * np.exp(1j * angle)).mean() * np.exp(-t / T2)
            out.append(xy * np.exp(1j * phase))
        end = steps * STEP
        about = -2 * np.pi * (turns[-1] * z + spin_hz * end)
        xy = (m[:, 0] + 1j * m[:, 1]) * np.exp(1j * about)
        m = relax(np.stack([xy.real, xy.imag, m[:, 2]], 1), end)
    return np.array(out) / 1j  # dM/dt = M x B tips z about x towards y: a real signal


def played(seq, *, b0=0.0, full=True, device="cpu"):
    """The samples of one cell at the origin."""
    m = maps(t1=1e3 * T1, t2=1e3 * T2)
    pd = 0 * m.pd
    pd[N // 2, N // 2] = 1.0
    m = dataclasses.replace(m, pd=pd)
    m = m if device == "cpu" else on_cuda(m)
    kw = {"pulses": FullPulses(slice_bins=1)} if full else {}
    scanner = dataclasses.replace(SCANNER, b0_hz=b0)
    out = play(
        seq,
        m,
        scanner,
        matrix=(N, N),
        noise_seed=None,
        min_amplitude=1e-6,
        **kw,
    )
    return out.signal[0].cpu().numpy() * N


DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not (gpu.available() and torch.cuda.is_available()), reason="no CUDA device"
        ),
    ),
]


def apart(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("full", [False, True], ids=["hard", "full"])
@pytest.mark.parametrize("spin_hz", [0.0, 7.0, -7.0])
@pytest.mark.parametrize("step", [0.0, 50.0, 117.0])
def test_pulses_follow_the_bloch_equations(step, spin_hz, full, device):
    seq = echoes(step)
    want = physical(seq, step, spin_hz=spin_hz)
    assert apart(played(seq, b0=spin_hz, full=full, device=device), want) < 5e-3


def test_the_reference_tells_the_two_signs_apart():
    """The mirrored phases, which hard pulses once played, have the size of the right signal and another phase."""
    want, mirrored = physical(echoes(117.0), 117.0), physical(echoes(-117.0), -117.0)
    assert np.linalg.norm(mirrored) == pytest.approx(np.linalg.norm(want), rel=1e-3)
    assert apart(mirrored, want) > 0.1


def test_a_spin_at_the_frequency_of_the_pulse_falls_in_phase():
    seq = echoes(0.0, pulse_hz=3000.0)
    kw = {"spin_hz": 3000.0, "pulse_hz": 3000.0}
    want, got = physical(seq, 0.0, **kw), played(seq, b0=3000.0)
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 2e-2
    assert np.degrees(np.angle(got[1:] / got[:-1])).mean() == pytest.approx(-10.8, abs=0.1)


def test_a_pulse_is_asked_for_with_the_phase_of_the_file_and_played_with_its_negative():
    def one(hz):
        b = Builder()
        b.pulse(FLIP, 70.0, "e", hz=hz)
        b.grad(1000, x=-0.5 * (N + 10) / FOV)
        b.read(N, 10, FOV)
        return b.sequence().native

    asked = _native.sequence_pulses(one(300.0))[0]
    assert (asked["offset_hz"], asked["phase_rad"]) == pytest.approx((300.0, np.radians(70.0)))
    played = _native.sequence_periods(one(0.0), 1.5)[0][0]["phase_rad"]
    assert np.exp(1j * played) == pytest.approx(np.exp(-1j * np.radians(70.0)), abs=1e-9)
