"""``flow_sum`` against the sum over cells, lines and samples in double precision, at the ends of what a
scan asks for."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import flow_sum
from spectramr_io.flow_sum import AtRest, Motion, by_line, lines_of, summed

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))]  # fmt: skip


def scan(device, *, n=300, matrix=(12, 40, 48), fov=(0.24, 0.24, 0.06), speeds=((0.5, -0.2, 0.1),),
         venc=1.5, te=4e-3, dwell=1e-5, sigma=None, own=None, fast=0, b0_hz=30.0, few_hz=None, seed=0):  # fmt: skip
    """The arguments of ``summed`` for ``n`` cells in three vessels: a readout along x at ``te`` s, phase
    encodings whose moments grow with ``k``, and an encoding lobe of half a cycle at ``venc`` m/s.
    ``few_hz`` is the off-resonance of 5 of the cells, which cells evenly spaced by number would miss.
    With ``own`` m/s every cell has a speed of its own in every state; ``fast`` of the cells keep theirs, as on
    the axis of a vessel, and the others lie at its wall, with a tenth of the speed and of the ``unit``."""
    r, (nz, ny, nx) = np.random.default_rng(seed), matrix
    ky, kz = (v.ravel() for v in np.meshgrid(
        (np.arange(ny) - ny // 2) / fov[1], (np.arange(nz) - nz // 2) / fov[2], indexing="xy"))  # fmt: skip
    m1 = np.column_stack([np.full(nz * ny, 0.25 / venc), te * 0.6 * ky + 0.5 / venc, te * 0.6 * kz])
    t = (np.arange(nx) - nx // 2) * dwell
    kx, gained = t / dwell / fov[0], (te + t / 2) * t / dwell / fov[0]
    on = lambda v: torch.as_tensor(v, device=device)  # noqa: E731
    vessel = r.integers(0, 3, n)
    where = r.uniform(-0.5, 0.5, (3, n)) * np.array([[0.9], [0.9], [1.0]]) * np.array([fov]).T
    unit = r.normal(size=(3, n))
    unit *= r.uniform(0, 1, n) / np.linalg.norm(unit, axis=0)
    slow = np.where(np.arange(n) < n - fast, 0.1, 1.0) if fast else np.ones(n)
    unit *= slow
    weights = (r.normal(size=(2, n)) + 1j * r.normal(size=(2, n))).astype(np.complex64)
    turns, size = r.uniform(-b0_hz, b0_hz, n), r.uniform(0.2, 1.0, n)
    if few_hz is not None:
        between = np.setdiff1d(np.arange(n), np.arange(640) * n // 640)
        turns[r.choice(between, 5, replace=False)] = few_hz
    rest = on(size * np.exp(-2j * np.pi * (te + t)[:, None] * turns))

    def along(samples, cells, exact):
        rows = rest[samples][:, cells]
        return rows if exact else rows.to(torch.complex64)

    def of(values):
        return torch.exp(-2j * np.pi * on(te + t)[:, None] * values[0])

    at_rest = AtRest(along, on(turns)[None], of)
    states = []
    for i, speed in enumerate(np.asarray(speeds)):
        spread = None if sigma is None else on(sigma * (i + 1) / len(speeds) * r.uniform(0, 1, n))
        some = None if len(speeds) == 1 else on(np.arange(i, nz * ny, len(speeds)))
        held = on(r.uniform(0.5, 2.0, n).astype(np.float32))
        each = None if own is None else on(r.uniform(-own, own, n) * slow)
        states.append(Motion(on(speed), held, some, spread, each))
    lines = lines_of(ky, kz, m1, device)
    geometry = on(np.column_stack([ky, kz])), on(m1), on(where)
    args = on(kx), on(gained), on(where), on(unit), on(vessel), on(weights), at_rest, states
    return lines, args, geometry


def direct(args, geometry, state):
    """``(line, coil, sample)`` complex128 of the lines of ``state``."""
    kx, gained, where, unit, vessel, weights, at_rest, _ = args
    (k, m1, _), out = geometry, []
    v, held = unit * state.of(vessel), state.held.double()
    rest = at_rest.along(torch.arange(len(kx), device=kx.device), slice(None), True)
    for j in range(len(k)) if state.lines is None else state.lines.tolist():
        moment = m1[j][None].repeat(len(kx), 1)
        moment[:, 0] += gained
        turns = kx[:, None] * where[0] + k[j] @ where[1:] + moment @ v
        rows = rest * torch.polar(held.expand_as(turns), -2 * math.pi * turns)
        if state.sigma is not None:
            rows = rows * (-2 * (math.pi * moment.norm(dim=1)[:, None] * state.sigma) ** 2).exp()
        out.append(weights.to(torch.complex128) @ rows.T)
    return torch.stack(out)


def ranges(states):
    """The spreads and the speeds that the fits must hold, as ``summed`` takes them."""
    many = lambda n: torch.stack([getattr(s, n) for s in states])  # noqa: E731
    widest = None if states[0].sigma is None else many("sigma").amax(0)
    if states[0].each is None:
        return {"widest": widest}
    return {"widest": widest, "reach": torch.stack([many("each").amin(0), many("each").amax(0)])}


def error(got, want):
    return float((got - want).norm() / want.norm())


REVERSING = [(0.8, -0.4, 0.2), (-0.3, 0.5, -0.2), (0.0, 0.0, 0.0)]
BEATS = np.random.default_rng(5).uniform(-0.6, 1.2, (40, 3))
CASES = {
    "usual": {},
    "one cell": {"n": 1},
    "5 m/s": {"speeds": ((5.0, -4.0, 3.0),), "venc": 5.0},
    "venc 5 cm/s": {"venc": 0.05, "te": 8e-3},
    "long echo and readout": {"te": 20e-3, "dwell": 6e-5, "b0_hz": 200.0},
    "all of these": {"speeds": ((5.0, 4.0, -3.0),), "venc": 0.05, "te": 20e-3, "dwell": 6e-5},
    "large": {"matrix": (16, 256, 256), "n": 200},
    "reversing": {"speeds": REVERSING},
    "beats": {"speeds": BEATS},
    "turbulent": {"speeds": REVERSING, "sigma": 0.5},
    "walls that move": {"speeds": REVERSING, "own": 1.5},
    "walls that move, a few fast cells": {
        "speeds": REVERSING,
        "own": 3.0,
        "fast": 5,
        "te": 8e-3,
        "matrix": (4, 160, 160),
    },
    "walls and turbulence, venc 20 cm/s": {"speeds": BEATS, "own": 1.0, "sigma": 0.4, "venc": 0.2},
    "a few cells off resonance": {
        "n": 2902,
        "few_hz": 3000.0,
        "seed": 1,
        "dwell": 4e-5,
        "te": 11e-3,
    },
    "a few cells far off resonance": {
        "n": 2902,
        "few_hz": 1500.0,
        "seed": 2,
        "dwell": 1e-4,
        "te": 11e-3,
        "matrix": (4, 48, 128),
    },
    "at rest and turbulent": {"speeds": ((0.0, 0.0, 0.0),), "sigma": 1.0, "venc": 0.5},
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
def test_the_tiles_agree_with_the_sum_in_double_precision(device, name):
    lines, args, geometry = scan(device, **CASES[name])
    got = list(summed(lines, *args, args[-1][0].speed[None], **ranges(args[-1])))
    assert len(got) == len(args[-1])
    for state, one in zip(args[-1], got, strict=True):
        assert error(one, direct(args, geometry, state)) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["usual", "beats", "turbulent", "walls that move"])
@pytest.mark.parametrize("base", [1.0, 0.0])
def test_line_by_line_agrees_with_the_sum_in_double_precision(device, name, base):
    _, args, geometry = scan(device, **CASES[name])
    kx, gained, where, unit, vessel, weights, at_rest, states = args
    k, m1, _ = geometry
    every = torch.arange(len(kx), device=kx.device)

    def seen(lines):
        turns = kx[:, None] * where[0] + (k[lines] @ where[1:])[:, None]
        return at_rest.along(every, slice(None), False) * flow_sum.phasor(turns)

    more = torch.zeros(len(k), len(kx), 3, dtype=torch.float64, device=kx.device)
    more[..., 0] = gained
    totals = [weights.new_zeros((len(k), len(weights), len(kx))) for _ in states]
    by_line(seen, m1, more, unit, vessel, weights, states, totals, base)
    still = Motion(0 * states[0].speed, torch.full_like(states[0].held, base))
    for state, total in zip(states, totals, strict=True):
        some = slice(None) if state.lines is None else state.lines
        rest = direct(args, geometry, Motion(still.speed, still.held, state.lines))
        assert error(total[some] + rest, direct(args, geometry, state)) < 1e-6


@pytest.mark.parametrize("more", [{}, {"sigma": 0.5}, {"sigma": 0.5, "own": 1.0}])
def test_a_state_has_the_same_sum_alone_and_among_those_of_its_beat(more):
    lines, args, _ = scan("cpu", speeds=REVERSING, **more)
    beat, kw = torch.stack([s.speed for s in args[-1]]), ranges(args[-1])
    together = list(summed(lines, *args, beat, **kw))
    for i, state in enumerate(args[-1]):
        assert torch.equal(next(summed(lines, *args[:-1], [state], beat, **kw)), together[i])


def test_the_rows_of_the_fit_follow_from_the_scan(monkeypatch):
    sizes, fit = [], flow_sum._fit

    def counted(rows):
        chosen, into = fit(rows)
        sizes.append(len(chosen))
        return chosen, into

    monkeypatch.setattr(flow_sum, "_fit", counted)
    shape = {"matrix": (4, 160, 160), "n": 50}
    for speed in (0.1, 3.0, 40.0):
        lines, args, _ = scan("cpu", speeds=((speed,) * 3,), te=10e-3, **shape)
        next(summed(lines, *args, args[-1][0].speed[None]))
    (slow_y, slow_x), (y, x), fast = sizes[:2], sizes[2:4], sizes[4:]
    assert slow_y < y < 160 and slow_x < x < 160
    assert fast == [160, 160]  # nothing is gained, every row is taken


def test_lines_that_do_not_follow_their_phase_encoding_have_no_rows():
    ky, kz = np.array([0.0, 1.0, 0.0, 1.0]), np.array([0.0, 0.0, 2.0, 2.0])
    m1 = np.column_stack([0 * ky + 3e-3, 1e-3 * ky, 2e-3 * kz])
    assert lines_of(ky, kz, m1, "cpu").mx == 3e-3
    for axis in range(3):
        other = m1.copy()
        other[3, axis] += 1e-4
        assert lines_of(ky, kz, other, "cpu") is None
