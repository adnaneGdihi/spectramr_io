r"""What the time between two pulses makes of the pools of a cell: relaxation, exchange, diffusion and
labelled blood. SIMULATED.

A coherence of moment :math:`K` obeys the Bloch-Torrey equations of the pools (Karger's for two),

.. math:: \dot F = (-R_2 - 2\pi i\,\delta + X)\,F - 4\pi^2\,k(t)^T D\,k(t)\,F, \qquad k(t) = K + q(t),

with :math:`X` the exchange and :math:`D` a tensor for every pool. Pools that do not exchange, or that diffuse
alike, have a closed form. The others are stepped: the exact exponential of the first bracket on both sides of
that of the second, over so many pieces of the gradient that the two hardly change in one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products

__all__ = ["Materials", "Pieces", "applied", "exponent", "pieces_of"]

#: The entries of a tensor ``xx, yy, zz, xy, xz, yz``, and how often a weighting counts each.
_SIX = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_TWICE = (1.0, 1.0, 1.0, 2.0, 2.0, 2.0)
#: Exchange times seconds that one piece may hold, and the fewest and most pieces of a period.
_PIECE, _LEAST, _MOST = 0.02, 16, 512
#: Attenuation by which pools must differ before exchange and diffusion are stepped together.
_ALIKE = 1e-5
_RASTER_S = 1e-5


def exponent(bt: Any, d: Any) -> Any:
    """``B : D`` of ``bt`` ``(route, 6)`` s/mm^2 and ``d`` ``(material, pool, 6)``: ``(route, material, pool)``."""
    twice = bt.new_tensor(_TWICE)
    with exact_products(bt):
        return ((bt * twice) @ d.flatten(0, 1).mT).unflatten(1, d.shape[:2])


def _most(bt: np.ndarray) -> float:
    return float(bt[:, :3].sum(1).max(initial=0.0))


def applied(e: Any, x: Any, of: Any, pairs: list[tuple[int, int]]) -> Any:
    """The propagator ``e``, ``(route or 1, material, pool)`` or ``(route or 1, material, pool, pool)``, on ``x``
    ``(route, pool, spin)`` of the materials ``of`` ``(spin,)``. ``pairs`` are the entries that are not 0."""
    if e.ndim == 3:
        return x * e[:, of].mT
    out = x.new_zeros(x.shape)
    for p, q in pairs:
        out[:, p] += e[:, of, p, q] * x[:, q]
    return out


@dataclass(frozen=True)
class Pieces:
    """A period cut in equal pieces: ``dt`` s each, with ``int q dt`` ``(piece, 3)`` and ``int q q dt``
    ``(piece, 6)`` of the moment ``q`` since the pulse."""

    dt: float
    first: np.ndarray
    second: np.ndarray

    def weighting(self, k: Any) -> Any:
        """``(piece, route, 6)`` s/mm^2 of the coherences ``k`` ``(route, 3)`` cycles/m at the pulse."""
        first, second = (k.new_tensor(v) for v in (self.first, self.second))
        import torch

        own = torch.stack([k[:, a] * k[:, c] for a, c in _SIX], 1) * self.dt
        cross = torch.stack(
            [k[:, a] * first[:, None, c] + k[:, c] * first[:, None, a] for a, c in _SIX], 2
        )
        return 4e-6 * math.pi**2 * (own + cross + second[:, None])


def pieces_of(seq: Any, start_s: float, dt_s: float, fastest: float) -> Pieces:
    """The gradients of ``seq`` from ``start_s`` for ``dt_s``, in pieces for a rate of exchange ``fastest`` 1/s."""
    count = int(np.clip(math.ceil(fastest * dt_s / _PIECE), _LEAST, _MOST))
    per = max(1, math.ceil(dt_s / count / _RASTER_S))
    h = dt_s / (count * per)
    g = np.asarray(seq.native.gradients(start_s + 0.5 * h, h, count * per))
    q = np.concatenate([np.zeros((1, 3)), np.cumsum(g * h, 0)])
    a, b = q[:-1], q[1:]
    first = 0.5 * h * (a + b)
    second = [
        h / 3 * (a[:, i] * a[:, j] + b[:, i] * b[:, j] + 0.5 * (a[:, i] * b[:, j] + b[:, i] * a[:, j]))
        for i, j in _SIX
    ]  # fmt: skip
    grouped = lambda v: v.reshape(count, per, -1).sum(1)  # noqa: E731
    return Pieces(dt_s / count, grouped(first), grouped(np.stack(second, 1)))


class Materials:
    """The distinct tissues of a play, float64: ``t1``, ``t2`` (s), ``shift`` (Hz) and ``m0`` ``(material, pool)``,
    ``d`` ``(material, pool, 6)`` mm^2/s, ``rate`` ``(material, pool, pool)`` 1/s or None, ``bound`` the index of the
    pool without a transverse part or None, and of labelled blood ``flow`` (1/s) and ``transit`` (s)
    ``(material,)``."""

    def __init__(
        self, t1: Any, t2: Any, shift: Any, m0: Any, d: Any, rate: Any = None,
        bound: int | None = None, flow: Any = None, transit: Any = None,
    ) -> None:  # fmt: skip
        import torch

        self.m0, self.d, self.bound = m0, d, bound
        there = m0 > 0
        r1 = torch.where(there, 1.0 / torch.where(there, t1, 1.0), 0.0)
        r2 = torch.where(there, 1.0 / torch.where(there, t2, 1.0), 0.0)
        self.flow, self.transit = flow, transit
        if flow is not None:  # blood brings and takes the water of every pool but the bound one
            self.supplied = torch.ones_like(m0[0])
            if bound is not None:
                self.supplied[bound] = 0.0
            r1 = r1 + flow[:, None] * self.supplied * there
            self.arrives = transit.min().item(), transit.max().item()
        self.r1, n = r1, m0.shape[1]
        self.pairs = [(p, p) for p in range(n)]
        self.fastest = 0.0
        along, across = -r1, torch.complex(-r2, -2.0 * math.pi * shift)
        if rate is not None and bool(rate.any()):
            eye = torch.eye(n, dtype=torch.bool, device=rate.device)
            seen = torch.ones(n, dtype=rate.dtype, device=rate.device)
            if bound is not None:
                seen[bound] = 0.0
            # What the bound pool takes from water is in the T2 of water.
            free = rate * seen[:, None] * seen
            along = torch.diag_embed(along) + rate.mT - torch.where(eye, rate.sum(2)[:, None], 0.0)
            flows = free.mT - torch.where(eye, free.sum(2)[:, None], 0.0)
            across = torch.diag_embed(across) + flows
            linked = (rate.amax(0) > 0) | eye
            with exact_products(rate):
                for _ in range(n):  # what flows on from pool to pool
                    linked = (linked.double() @ linked.double()) > 0
            self.pairs = [(int(p), int(q)) for p, q in linked.nonzero().tolist()]
            self.fastest = float(rate.sum(2).amax())
        self.along, self.across = along, across
        self._kept: dict[float, tuple[Any, Any, Any]] = {}
        wide = d.amax(1) - d.amin(1)
        self.unlike = float(wide.abs().amax()) if n > 1 else 0.0
        self.largest = float(d.abs().amax())

    def _exp(self, a: Any, dt: float) -> Any:
        import torch

        return torch.exp(a * dt) if a.ndim == 2 else torch.linalg.matrix_exp(a * dt)

    def between(self, dt: float) -> tuple[Any, Any, Any]:
        """``(across, along, recovery (material, pool))`` over ``dt`` s without a gradient."""
        kept = self._kept.get(dt)
        if kept is None:
            along = self._exp(self.along, dt)
            if along.ndim == 2:
                back = -(self.along * dt).expm1() * self.m0
            else:
                back = self.m0 - (along * self.m0[:, None]).sum(2)
            kept = self._exp(self.across, dt), along, back
            if len(self._kept) > 64:
                self._kept.clear()
            self._kept[dt] = kept
        return kept

    def together(self, bt: np.ndarray) -> bool:
        """Whether exchange and a weighting ``bt`` must be stepped together."""
        return self.across.ndim == 3 and _most(bt) * self.unlike >= _ALIKE

    def carried(
        self, x: Any, of: Any, dt: float, stored: bool, bt: np.ndarray, k: Any, pieces: Any
    ) -> Any:
        """``x`` ``(route, pool, spin)`` after a period, those along z if ``stored``. ``bt`` ``(route, 6)``, on the host, is the
        weighting of every route and ``k`` ``(route, 3)`` its moment at the pulse; ``pieces()`` cuts the period."""
        import torch

        e = self.between(dt)[int(stored)]
        if _most(bt) * self.largest < 1e-7:
            return applied(e.to(x.dtype)[None], x, of, self.pairs)
        if not self.together(bt):
            weigh = torch.exp(-exponent(self.d.new_tensor(bt), self.d)).to(torch.float32)
            return applied(e.to(x.dtype)[None], x, of, self.pairs) * weigh[:, of].mT
        cut = pieces()
        half = self._exp(self.along if stored else self.across, 0.5 * dt / len(cut.first))
        if stored:
            own = [k[:, a] * k[:, c] for a, c in _SIX]
            steps = (4e-6 * math.pi**2 * cut.dt * torch.stack(own, 1)).expand(
                len(cut.first), -1, -1
            )
        else:
            steps = cut.weighting(k)
        with exact_products(half):
            whole, total = half @ half, half.expand(len(k), -1, -1, -1)
            for i, step in enumerate(steps):
                left = torch.exp(-exponent(step, self.d))[..., None] * total
                total = (whole if i + 1 < len(steps) else half) @ left
        return applied(total.to(x.dtype), x, of, self.pairs)

    def seen(self, times: Any) -> Any:
        """``(sample, material, pool)`` complex: what a sample ``times`` s after a moment, evenly spaced, sees of the
        transverse magnetisation that every pool has then."""
        import torch

        if self.across.ndim == 2:
            out = torch.exp(times[:, None, None] * self.across)
        else:
            row = torch.linalg.matrix_exp(self.across * times[0]).sum(1)
            step = torch.linalg.matrix_exp(
                self.across * (times[-1] - times[0]) / max(1, len(times) - 1)
            )
            rows = [row]
            with exact_products(row):
                for _ in range(len(times) - 1):
                    rows.append((rows[-1][:, None] @ step)[:, 0])
            out = torch.stack(rows)
        if self.bound is not None:
            out = out.clone()
            out[..., self.bound] = 0.0
        return out

    def alike(self) -> bool:
        """Whether every pool decays and turns alike after a pulse, so that they are read as one."""
        if self.across.ndim == 3 or self.bound is not None:
            return self.m0.shape[1] == 1
        there = self.m0 > 0
        first = self.across[:, :1]
        return bool(((self.across - first).abs() * there <= 1e-9 * first.abs()).all())

    def delivered(self, start_s: float, dt: float, label: Any) -> Any:
        """``(material, pool)``: what labelled blood of ``label`` that arrives from ``start_s`` for ``dt`` s changes in
        the magnetisation along z at the end. Every pool but the bound one takes its share, or None if none arrives."""

        from spectramr_io.perfusion_kinetics import LABELS

        kind = label.labelling
        alpha = LABELS[kind.kind][1] if kind.efficiency is None else kind.efficiency
        r1b, out = 1.0 / label.t1_blood_s, None
        rule = self._linked if self.along.ndim == 3 else self._apart
        for begun in label.starts_s:
            since = start_s - begun
            if since >= self.arrives[1] + kind.label_s or since + dt <= self.arrives[0]:
                continue
            low = (begun + self.transit - start_s).clamp(0.0, dt)[:, None]
            high = (begun + kind.label_s + self.transit - start_s).clamp(0.0, dt)[:, None]
            came = rule(self.m0 * self.supplied, low, high, dt, since, r1b, kind.kind == "pulsed")
            out = came if out is None else out + came
        return None if out is None else -2.0 * alpha * self.flow[:, None] * out

    def _apart(
        self, source: Any, low: Any, high: Any, dt: float, since: float, r1b: float, pulsed: bool
    ) -> Any:
        """What is left at the end of a period of ``source`` per s that came from ``low`` to ``high`` ``(material, 1)``,
        with the pools by themselves. A ``pulsed`` label relaxes from its pulse, ``since`` s ago, until it arrives."""
        import torch

        if pulsed:
            gap = self.r1 - r1b
            flat = gap.abs() < 1e-9
            grown = (torch.exp(gap * high) - torch.exp(gap * low)) / torch.where(flat, 1.0, gap)
            left = torch.where(flat, high - low, grown) * torch.exp(-self.r1 * dt - r1b * since)
        else:
            r1 = self.r1.masked_fill(self.r1 == 0, 1.0)  # an empty pool
            left = (torch.exp(-r1 * (dt - high)) - torch.exp(-r1 * (dt - low))) / r1
            left = left * torch.exp(-self.transit * r1b)[:, None]
        return left * source

    def _linked(
        self, source: Any, low: Any, high: Any, dt: float, since: float, r1b: float, pulsed: bool
    ) -> Any:
        """:meth:`_apart` for pools that exchange, from one exponential of their rates with ``source`` as a further
        column: exact, and without the inverse, which an empty pool does not have."""
        import torch

        n = source.shape[1]
        a = self.along.new_zeros((len(source), n + 1, n + 1))
        a[:, :n, :n] = self.along
        if pulsed:
            a[:, :n, :n] += r1b * torch.eye(n, dtype=a.dtype, device=a.device)
        a[:, :n, n] = source
        came = torch.linalg.matrix_exp(a * (high - low)[..., None])[:, :n, n]
        came = came * torch.exp(-r1b * (high + since if pulsed else self.transit[:, None]))
        after = torch.linalg.matrix_exp(self.along * (dt - high)[..., None])
        return (after * came[:, None]).sum(2)
