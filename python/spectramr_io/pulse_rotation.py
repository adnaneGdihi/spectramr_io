"""What an RF pulse does to a cell, from its samples and the gradients beneath them.

A pulse is the product of the rotations of its samples, a spinor ``(a, b)`` with
``U = [[a, -b*], [b, a*]]``. The free precession up to its centre and on from there is divided out,
because the sequence engine plays it: what is left turns slowly with the field, and equals a hard
pulse where the pulse is short. The frame is the engine's, where a spin of positive frequency has a
falling phase, so the phases of the file enter with their sign reversed.

A pulse under a constant gradient depends on a cell only by its frequency and its B1. It is then
computed on a grid of both and interpolated by cubics; :class:`Rotation` measures the error of that
between the nodes and refines the grid, or steps every cell, until it is below the bound asked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products

__all__ = ["PulseSamples", "Rotation", "distinct_pulses", "relaxation_error", "stepped", "unmerged"]

#: Elements ``(step, cell)`` that are composed at once.
_AT_ONCE = 1 << 23
#: Points the interpolation is checked on.
_CHECKED = 512
#: Nodes a table may have.
_NODES = 1 << 20


@dataclass(frozen=True)
class PulseSamples:
    """One pulse as steps of constant ``b_hz`` (complex, of the file) and gradient ``(step, 3)`` Hz/m,
    each ``dt_s`` long, of which ``before_s`` lie ahead of the centre."""

    b_hz: np.ndarray
    grad: np.ndarray
    dt_s: np.ndarray
    before_s: np.ndarray
    offset_hz: float

    @property
    def constant(self) -> bool:
        return bool((np.ptp(self.grad, axis=0) <= 1e-9 * np.abs(self.grad).max()).all())

    @property
    def duration_s(self) -> float:
        return float(self.dt_s.sum())


def unmerged(p: dict) -> PulseSamples:
    """A row of ``_native.sequence_pulses``, one step per RF sample."""
    before = np.clip(0.5 * p["dt_s"] - p["t_s"], 0.0, p["dt_s"])
    return PulseSamples(p["re"] + 1j * p["im"], p["grad"], p["dt_s"], before, p["offset_hz"])


def _merged(p: PulseSamples) -> PulseSamples:
    """Equal neighbouring samples as one step: a block pulse is a single one."""
    new = np.ones(len(p.b_hz), bool)
    new[1:] = (np.diff(p.b_hz) != 0) | (np.diff(p.grad, axis=0) != 0).any(1)
    at = np.flatnonzero(new)
    dt, before = (np.add.reduceat(v, at) for v in (p.dt_s, p.before_s))
    return PulseSamples(p.b_hz[at], p.grad[at], dt, before, p.offset_hz)


def distinct_pulses(seq: Any, field_t: float) -> tuple[list[PulseSamples], list[int]]:
    """The different pulses of ``seq`` and the one of each RF event in play order. Two events that
    differ in their phase or frequency offset alone share their samples but not their offset."""
    from spectramr_io import _native

    found: dict[tuple, int] = {}
    out, index = [], []
    for p in _native.sequence_pulses(seq.native, field_t):
        key = (p["offset_hz"], *(p[n].tobytes() for n in ("re", "im", "t_s", "dt_s", "grad")))
        if key not in found:
            found[key] = len(out)
            out.append(_merged(unmerged(p)))
        index.append(found[key])
    return out, index


def _product(a: Any, b: Any) -> tuple[Any, Any]:
    """The spinors ``(step, cell)`` multiplied in order of play, in pairs."""
    import torch

    while len(a) > 1:
        rest = (a[-1:], b[-1:]) if len(a) % 2 else None
        a1, b1, a2, b2 = a[:-1:2], b[:-1:2], a[1::2], b[1::2]
        a, b = a2 * a1 - b2.conj() * b1, b2 * a1 + a2.conj() * b1
        if rest is not None:
            a, b = torch.cat((a, rest[0])), torch.cat((b, rest[1]))
    return a[0], b[0]


def stepped(pulse: PulseSamples, f_hz: Any, b1: Any, at_m: Any = None, waves: Any = None) -> Any:
    """``(2, cell)``: the spinor of ``pulse`` in cells of frequency ``f_hz`` ``(cell,)`` and transmit
    scale ``b1`` (real or complex) at ``at_m`` ``(3, cell)``; without ``at_m`` the gradient is in
    ``f_hz``. ``waves`` complex ``(step, channel)`` in Hz replaces the samples, for ``b1``
    ``(channel, cell)``."""
    import torch

    real, dev = f_hz.dtype, f_hz.device
    wide = torch.complex128 if real == torch.float64 else torch.complex64

    def host(v: np.ndarray, kind: Any = real) -> Any:
        return torch.from_numpy(np.ascontiguousarray(v)).to(dev, kind)

    dt, before = host(pulse.dt_s)[:, None], host(pulse.before_s)[:, None]
    wave = host(pulse.b_hz if waves is None else waves, wide)
    grad = host(pulse.grad)
    size = max(1, _AT_ONCE // len(pulse.dt_s))
    out = []
    for i in range(0, f_hz.numel(), size):
        part = slice(i, i + size)
        x = (f_hz[part] - pulse.offset_hz)[None]
        if at_m is not None:
            with exact_products(grad):
                x = x + grad @ at_m[:, part].to(real)
        x = x.expand(len(dt), -1)
        with exact_products(wave):
            rf = wave[:, None] * b1[part] if waves is None else wave @ b1[:, part].to(wide)
        rf = rf.to(wide).conj()
        angle = torch.sqrt(rf.real**2 + rf.imag**2 + x**2)
        s = math.pi * dt * torch.sinc(dt * angle)
        a, b = _product(torch.complex(torch.cos(math.pi * dt * angle), x * s), -1j * rf * s)
        lead, whole = (x * before).sum(0), (x * dt).sum(0)
        a = a * torch.exp(-1j * math.pi * whole)
        b = b * torch.exp(1j * math.pi * (whole - 2.0 * lead))
        out.append(torch.stack((a, b)))
    return torch.cat(out, 1) if out else torch.zeros((2, 0), dtype=wide, device=dev)


def _cubic(u: Any, n: int) -> tuple[Any, Any]:
    """The first of four nodes around ``u`` (in grid steps) and the weights of the cubic through them."""
    import torch

    i = (torch.floor(u) - 1).clamp(0, n - 4)
    t = u - i
    w = torch.stack((
        -(t - 1) * (t - 2) * (t - 3) / 6, t * (t - 2) * (t - 3) / 2,
        -t * (t - 1) * (t - 3) / 2, t * (t - 1) * (t - 2) / 6,
    ))  # fmt: skip
    return i.long(), w


def _span(v: Any) -> tuple[float, float]:
    import torch

    low, high = torch.stack((v.min(), v.max())).double().tolist()
    pad = max(1e-6, 1e-6 * max(abs(low), abs(high)))
    return low - pad, high + pad


class _Table:
    """The spinors of a pulse on ``shape`` nodes of ``(b1, frequency)`` over the ranges given."""

    def __init__(
        self, pulse: PulseSamples, spans: Any, shape: tuple[int, int], device: Any
    ) -> None:
        import torch

        (b0, b9), (f0, f9) = spans
        nb, nf = self.shape = shape
        f = torch.linspace(f0, f9, nf, dtype=torch.float64, device=device)
        b = torch.linspace(b0, b9, nb, dtype=torch.float64, device=device)
        self.pulse = pulse
        nodes = stepped(pulse, f.repeat(nb), b.repeat_interleave(nf))
        self.nodes = nodes.to(torch.complex64)
        self.spans, self.start = spans, (b0, f0)
        self.step = ((b9 - b0) / (nb - 1), (f9 - f0) / (nf - 1))

    def error(self) -> float:
        """The largest error on :data:`_CHECKED` points spread evenly over the ranges (an additive
        sequence of the plastic number), most of them far from a node."""
        import torch

        i = torch.arange(1, _CHECKED + 1, dtype=torch.float64, device=self.nodes.device)
        (b0, b9), (f0, f9) = self.spans
        b1 = b0 + (b9 - b0) * (i * 0.7548776662466927 % 1.0)
        f = f0 + (f9 - f0) * (i * 0.5698402909980532 % 1.0)
        return float((self.at(b1, f) - stepped(self.pulse, f, b1)).abs().max())

    def holds(self, spans: Any) -> bool:
        """Whether ``spans`` lie in the ranges of the table, but for their padding."""
        slack = [2e-5 * max(1.0, abs(a), abs(b)) for a, b in self.spans]
        pairs = zip(self.spans, spans, slack, strict=True)
        return all(a[0] <= b[0] + s and b[1] <= a[1] + s for a, b, s in pairs)

    def at(self, b1: Any, f_hz: Any) -> Any:
        """``(2, cell)`` complex64."""
        import torch

        nf, axes = self.shape[1], []
        for v, start, step, n in zip((b1, f_hz), self.start, self.step, self.shape, strict=True):
            axes.append(_cubic((v.double() - start) / step, n))
        (ib, wb), (jf, wf) = axes
        out = torch.zeros((2, len(b1)), dtype=torch.complex64, device=b1.device)
        for i in range(4):
            for j in range(4):
                out += self.nodes[:, (ib + i) * nf + jf + j] * (wb[i] * wf[j]).float()
        return out


class Rotation:
    """The spinors of one pulse in the cells of a stack of ``layers`` layers, whose tables it keeps."""

    def __init__(
        self, pulse: PulseSamples, *, tolerance: float, waves: Any = None, layers: int = 1
    ):
        self.pulse, self.tolerance, self.waves, self.layers = pulse, tolerance, waves, layers
        # The gradient is part of the frequency then.
        self.still = replace(pulse, grad=np.zeros_like(pulse.grad))
        self.table: _Table | None = None
        self.cells = 0
        #: The largest error found between the nodes; 0 where every cell was stepped.
        self.error = 0.0

    def of(self, f_hz: Any, b1: Any, at_m: Any, to_come_m: float = 0.0) -> Any:
        """Complex64 ``(2, cell)``. ``f_hz`` ``(cell,)`` is the off-resonance, ``b1`` the transmit
        scale, real or complex, or ``(channel, cell)`` with ``waves``, and ``at_m`` ``(3, cell)`` the
        places. ``to_come_m`` is how far along z the stack goes on."""
        import torch

        if self.waves is not None or not self.pulse.constant:
            out = stepped(self.pulse, f_hz.float(), b1, at_m, self.waves)
            return out.to(torch.complex64)
        gradient = self.pulse.grad[0]
        f = f_hz.double() + torch.from_numpy(gradient.copy()).to(f_hz.device) @ at_m.double()
        if not b1.is_complex():
            return self._interpolated(f, b1, gradient[2] * to_come_m)
        # The phase of the transmit field turns the axis of the pulse, no more.
        size = b1.abs()
        out = self._interpolated(f, size, gradient[2] * to_come_m)
        out[1] *= torch.where(size > 0, b1.conj() / size.clamp(min=1e-30), 1.0)
        return out

    def _interpolated(self, f: Any, b1: Any, ahead_hz: float) -> Any:
        cells = self.cells = f.numel()
        if cells * self.layers > 4 * _CHECKED:
            spans = (_span(b1), _span(f))
            table = self.table
            if table is None or not table.holds(spans):
                low, high = spans[1]
                spans = (spans[0], (low + min(0.0, ahead_hz), high + max(0.0, ahead_hz)))
                table = self._first(spans, f.device)
                while table is not None and (error := table.error()) > self.tolerance:
                    table = self._made(table.spans, [2 * n - 1 for n in table.shape], f.device)
                if table is not None:
                    self.table, self.error = table, max(self.error, error)
            if table is not None:
                return table.at(b1, f)
        import torch

        return stepped(self.still, f, b1).to(torch.complex64)

    def _first(self, spans: Any, device: Any) -> _Table | None:
        nf = max(33, math.ceil(8 * (spans[1][1] - spans[1][0]) * self.pulse.duration_s))
        return self._made(spans, (5 if spans[0][1] - spans[0][0] < 1e-3 else 17, nf), device)

    def _made(self, spans: Any, shape: Any, device: Any) -> _Table | None:
        """None where the table would have more nodes than there are cells."""
        room = min(_NODES, self.cells * self.layers)
        return _Table(self.still, spans, shape, device) if math.prod(shape) < room else None


def relaxation_error(pulse: PulseSamples, t1_s: Any, t2_s: Any, steps: int = 256) -> np.ndarray:
    """How far, per tissue, the magnetisation (over that of equilibrium) after ``pulse`` on resonance is
    from relaxation up to its centre, one rotation, and relaxation from there: the larger of a start along
    z and a start across. The reference relaxes between ``steps`` pieces of the pulse."""
    import torch

    t1, t2 = (np.asarray(v, dtype=np.float64).reshape(-1) for v in (t1_s, t2_s))
    pulse = _split(pulse, pulse.duration_s / steps)
    ends = np.linspace(0, len(pulse.dt_s), min(steps, len(pulse.dt_s)) + 1).round().astype(int)
    zero = torch.zeros(1, dtype=torch.float64)

    def turn(first: int, end: int) -> tuple[np.ndarray, float]:
        some = slice(first, end)
        dt = pulse.dt_s[some]
        # Split at its own end and start, so that nothing is divided out on resonance.
        part = PulseSamples(pulse.b_hz[some], 0.0 * pulse.grad[some], dt, dt, 0.0)
        a, b = stepped(part, zero, zero + 1.0)[:, 0].tolist()
        return _matrix(a, b), float(dt.sum())

    pieces = [turn(i, j) for i, j in pairwise(ends) if j > i]
    whole, total = turn(0, len(pulse.dt_s))
    ahead = float(pulse.before_s.sum())

    def relax(m: np.ndarray, dt: float) -> np.ndarray:
        e1, e2 = np.exp(-dt / t1), np.exp(-dt / t2)
        return np.stack((m[0] * e2, m[1] * e2, 1.0 + (m[2] - 1.0) * e1))

    worst = np.zeros(len(t1))
    for start in np.eye(3):
        m = np.repeat(start[:, None], len(t1), 1)
        once = relax(whole @ relax(m, ahead), total - ahead)
        for r, dt in pieces:
            m = relax(r @ relax(m, dt / 2), dt / 2)
        worst = np.maximum(worst, np.linalg.norm(m - once, axis=0))
    return worst


def _split(pulse: PulseSamples, longest: float) -> PulseSamples:
    """``pulse`` with no step longer than ``longest``."""
    n = np.maximum(1, np.ceil(pulse.dt_s / longest - 1e-9).astype(int))
    if n.max() == 1:
        return pulse
    dt = np.repeat(pulse.dt_s / n, n)
    until = np.cumsum(dt) - dt
    before = np.clip(pulse.before_s.sum() - until, 0.0, dt)
    return PulseSamples(
        np.repeat(pulse.b_hz, n), np.repeat(pulse.grad, n, axis=0), dt, before, pulse.offset_hz
    )


def _matrix(a: complex, b: complex) -> np.ndarray:
    """The rotation ``(3, 3)`` of ``(Mx, My, Mz)`` of a spinor."""

    def turned(m: complex, z: float) -> list[float]:
        t = a.conjugate() ** 2 * m - b * b * m.conjugate() + 2 * a.conjugate() * b * z
        up = (abs(a) ** 2 - abs(b) ** 2) * z - 2 * (a * b * m.conjugate()).real
        return [t.real, t.imag, up]

    return np.array([turned(1.0 + 0j, 0.0), turned(1j, 0.0), turned(0j, 1.0)]).T
