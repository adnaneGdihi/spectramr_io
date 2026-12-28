"""Labelled blood in a play: the kinetic model, and what several pools make of the label."""

import dataclasses
import math

import numpy as np
import pytest
import torch
from _pulse_helpers import apart, maps
from _spin_helpers import LongBuilder, one_line
from spectramr_io.perfusion_kinetics import Labelling
from spectramr_io.scanner_twin import ScannerCondition, play
from spectramr_io.spin_exchange import Materials
from spectramr_io.spin_physics import CellPools, LabelledBlood, SpinPhysics

SCANNER = ScannerCondition(1.5, n_coils=1, coil_seed=None)


def labelled(kind, delay_s, t1=1200.0, **kw):
    """The control less the label over the equilibrium, read by one 90 degree pulse ``delay_s`` after the label began
    (with a pulse of next to nothing at its start, from which the engine counts)."""
    b = LongBuilder()
    b.wait(1000)
    one_line(b, flip=1e-6, phase=0.0, sampled=False)
    before = b.sequence(ideal_spoiling=True).duration_s
    b.wait(round((delay_s - before) * 1e6 / 10) * 10)
    one_line(b, flip=90.0, phase=0.0, sampled=True)
    seq = b.sequence(ideal_spoiling=True)
    reads = seq.timeline()[0].t_excitation_s
    m = maps(t1=t1)
    label = LabelledBlood(
        (reads - delay_s,), 60.0, 0.8, Labelling(label_s=1.0, kind=kind), 1.35, **kw
    )
    out = [
        play(
            seq, m, SCANNER, matrix=m.pd.shape, noise_seed=None, physics=SpinPhysics(label=one)
        ).signal
        for one in (dataclasses.replace(label, control=True), label)
    ]
    return complex(torch.vdot(out[0].flatten(), (out[0] - out[1]).flatten()) / out[0].norm() ** 2)


def stepped_label(a, source, kind, *, t1b, transit, label_s, start_s, dt, steps=40_000):
    """``dM/dt = a M + s(t)`` over a period that begins ``start_s`` after the label, by Runge and Kutta."""

    def rate(t, m):
        t = start_s + t
        here = transit <= t < transit + label_s
        left = math.exp(-(t if kind == "pulsed" else transit) / t1b)
        return a @ m + here * left * source

    m, h = np.zeros(len(a)), dt / steps
    for i in range(steps):
        t = i * h
        k1 = rate(t, m)
        k2 = rate(t + h / 2, m + h / 2 * k1)
        k3 = rate(t + h / 2, m + h / 2 * k2)
        m = m + h / 6 * (k1 + 2 * k2 + 2 * k3 + rate(t + h * (1 - 1e-9), m + h * k3))
    return m


@pytest.mark.parametrize("kind", ["pseudo_continuous", "pulsed"])
@pytest.mark.parametrize("exchange", [False, True])
@pytest.mark.parametrize(("start_s", "dt"), [(0.0, 1.0), (0.3, 2.2), (1.0, 1.8)])
def test_label_that_arrives_in_pools_follows_their_rates(kind, exchange, start_s, dt):
    # Water, a bound pool that takes no blood and a pool that is empty.
    m0, r1, flow = np.array([1.0, 0.15, 0.0]), np.array([0.6, 1.0, 0.0]), 0.012
    rate = np.zeros((3, 3))
    if exchange:
        rate[0, 1], rate[1, 0] = 3.0, 20.0
    a = rate.T - np.diag(rate.sum(1) + r1 + flow * np.array([1.0, 0.0, 0.0]))
    one = lambda v: torch.tensor(v, dtype=torch.float64)[None]  # noqa: E731
    t1 = np.where(r1 > 0, 1.0 / np.where(r1 > 0, r1, 1.0), 1.0)
    held = Materials(
        one(t1), one([0.08, 1e-5, 1.0]), one([0.0] * 3), one(m0), torch.zeros(1, 3, 6).double(),
        one(rate), 1, one(flow), one(0.7),
    )  # fmt: skip
    label = LabelledBlood(
        (0.0,), 60.0, 0.7, Labelling(label_s=1.0, kind=kind, efficiency=0.9), 1.65
    )
    source = -2 * 0.9 * flow * np.array([1.0, 0.0, 0.0])
    want = stepped_label(
        a, source, kind, t1b=1.65, transit=0.7, label_s=1.0, start_s=start_s, dt=dt
    )
    assert held.delivered(start_s, dt, label)[0].numpy() == pytest.approx(want, rel=1e-4, abs=1e-9)
    assert held.delivered(1.8, dt, label) is None


@pytest.mark.parametrize("bins", [(0.5, 0.5), (0.9, 0.1)])
def test_two_equal_pools_carry_the_label_of_one(bins):
    b = LongBuilder()
    one_line(b, flip=1e-6, phase=0.0, sampled=False)
    b.wait(1_800_000)
    one_line(b, flip=90.0, phase=0.0, sampled=True)
    seq, m = b.sequence(ideal_spoiling=True), maps(t1=1200.0)
    label = LabelledBlood((0.0,), 60.0, 0.8, Labelling(label_s=1.0), 1.35)
    whole = torch.ones(2, *m.pd.shape)
    split = CellPools(
        share=whole * torch.tensor(bins)[:, None, None], t1_ms=torch.stack([m.t1_ms] * 2),
        t2_ms=torch.stack([m.t2_ms] * 2), shift_ppm=(0.0, 0.0),
    )  # fmt: skip

    def difference(pools):
        got = [
            play(seq, m, SCANNER, matrix=m.pd.shape, noise_seed=None,
                 physics=SpinPhysics(pools=pools, label=one)).signal
            for one in (dataclasses.replace(label, control=True), label)
        ]  # fmt: skip
        return got[0] - got[1]

    assert float(difference(None).norm()) > 0
    assert apart(difference(split), difference(None)) < 2e-3


@pytest.mark.parametrize("kind", ["pseudo_continuous", "pulsed"])
@pytest.mark.parametrize("delay_s", [0.6, 1.3, 2.5])
def test_labelled_blood_is_that_of_the_kinetic_model(kind, delay_s):
    model = Labelling(label_s=1.0, kind=kind)
    after = delay_s - (1.0 if kind == "pseudo_continuous" else 0.0)
    one = torch.tensor(1.0, dtype=torch.float64)
    want = float(model.share(after, 60.0 * one, 0.8 * one, 1.2 * one, 1.35))
    got = labelled(kind, delay_s)
    assert got.real == pytest.approx(want, rel=2e-3, abs=1e-7) and abs(got.imag) < 1e-7
