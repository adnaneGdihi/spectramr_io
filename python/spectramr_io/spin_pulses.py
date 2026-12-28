r"""What an RF pulse does to the pools of a cell. SIMULATED.

:class:`HardPulses` turns every pool by the flip angle at its place, and takes from a bound pool what the
power of the pulse saturates, :math:`e^{-\int \pi\omega_1^2 g\,dt}`. :class:`FullOperators` solves the
Bloch-McConnell equations over the samples of the pulse: exchange, relaxation and the line of every pool
act while it lasts. A pulse of either kind may saturate, invert, excite or refocus.

A state is ``(F_K, F_-K, Z_K)`` of every pool, as in the sequence engine; an operator acts on
``(F_K, conj F_-K, Z_K)``, and the equilibrium that grows back during a pulse adds to ``K = 0``.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.dispatch import exact_products
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.pulse_rotation import distinct_pulses

__all__ = ["FullOperators", "HardPulses", "absorption"]

#: Offsets a line is computed at between the ends of their range, and rows of an operator made at once.
_NODES, _ROWS = 65, 4096


def absorption(lineshape: str, t2_us: Any, offset_hz: Any) -> Any:
    """``g`` in s of a bound pool of ``t2_us`` at ``offset_hz`` from its centre, tensors of one shape."""
    import torch

    kinds, of = torch.unique(t2_us, return_inverse=True)
    low, high = torch.stack((offset_hz.min(), offset_hz.max())).tolist()
    nodes = np.linspace(low, high, _NODES) if high - low > 1e-6 else np.array([low, low + 1.0])
    table = [
        [_native.saturation_lineshape(lineshape, f, t2) for f in nodes] if t2 > 0 else [0.0] * len(nodes)
        for t2 in kinds.tolist()
    ]  # fmt: skip
    g = torch.tensor(table, dtype=torch.float64, device=offset_hz.device)
    at = ((offset_hz - nodes[0]) / (nodes[1] - nodes[0])).clamp(0, len(nodes) - 1)
    i = at.floor().long().clamp(max=len(nodes) - 2)
    return g[of, i] + (at - i) * (g[of, i + 1] - g[of, i])


class HardPulses:
    """The pulses of ``periods`` as rotations by ``flip_deg`` times the transmit scale times
    ``scale(pulse, z)``. ``bound`` is None or ``(pool, g (spin,))`` with the absorption in s, for ``powers``, the
    ``int |b|^2 dt`` in Hz^2 s of every pulse."""

    def __init__(
        self, periods: list[dict], scale: Callable[..., Any] | None, bound: Any, powers: Any
    ):
        self.periods, self.scale, self.bound, self.powers = periods, scale, bound, powers
        self.around = [(0.0, 0.0)] * len(periods)

    def apply(self, i: int, amp: Any, travel: Any) -> Any:
        """``amp`` ``(state, 3, pool, spin)`` after pulse ``i``, with the spins where ``travel`` has them."""
        import torch

        p, b1 = self.periods[i], travel.b1(i)
        flip = b1 if self.scale is None else b1 * self.scale(i, travel.z_m(i))
        angle = torch.deg2rad(p["flip_deg"] * flip)
        s, c = torch.sin(angle).float(), torch.cos(angle).float()
        c2, s2, d = 0.5 * (1 + c), 0.5 * (1 - c), c
        e = cmath.exp(1j * p["phase_rad"])
        a, b, z = amp.unbind(1)
        turned = torch.stack((
            a * c2 + b.conj() * (e * e * s2) - z * (1j * e * s),
            b * c2 + a.conj() * (e * e * s2) - z.conj() * (1j * e * s),
            z * d + (a * (-1j * e.conjugate()) + b.conj() * (1j * e)) * (0.5 * s),
        ), 1)  # fmt: skip
        if self.bound is not None:
            pool, g = self.bound
            left = torch.exp(-4.0 * math.pi**3 * self.powers[i] * b1**2 * g)
            turned[:, :2, pool] = 0.0
            turned[:, 2, pool] = z[:, pool] * left.float()
        return turned


def _generator(materials: Any, of: Any, x_hz: Any, b_hz: Any, absorbed: Any) -> Any:
    """``(row, 3 P + 1, 3 P + 1)`` complex128 for the materials ``of``, ``x_hz`` off the pulse, under ``b_hz`` in the
    frame of the engine. The last column is the equilibrium."""
    import torch

    n = materials.m0.shape[1]
    across, along = materials.across, materials.along
    if across.ndim == 2:
        across, along = torch.diag_embed(across), torch.diag_embed(along)
    a = torch.zeros((len(of), 3 * n + 1, 3 * n + 1), dtype=torch.complex128, device=x_hz.device)
    turn = 2j * math.pi * x_hz[:, None, None] * torch.eye(n, device=x_hz.device)
    a[:, :n, :n] = across[of] - turn
    a[:, n : 2 * n, n : 2 * n] = across[of].conj() + turn
    a[:, 2 * n : 3 * n, 2 * n : 3 * n] = along[of].to(a.dtype)
    a[:, 2 * n : 3 * n, 3 * n] = (materials.r1 * materials.m0)[of].to(a.dtype)
    for p in range(n):
        z = 2 * n + p
        if p == materials.bound:
            a[:, p] = a[:, n + p] = 0.0
            a[:, z, z] -= absorbed * b_hz.abs() ** 2
            continue
        a[:, p, z], a[:, n + p, z] = -2j * math.pi * b_hz, 2j * math.pi * b_hz.conj()
        a[:, z, p], a[:, z, n + p] = -1j * math.pi * b_hz.conj(), 1j * math.pi * b_hz
    return a


class FullOperators:
    """The pulses of ``seq`` from their samples for spins of the materials ``of``, off resonance by ``f_hz``, with the
    transmit scale ``b1``, at ``z_m``, all ``(spin,)``. ``bound`` is None or ``(pool, T2 us, centre Hz, lineshape)``. Spins alike share an operator."""

    def __init__(
        self, seq: Any, field_t: float, periods: list[dict], materials: Any, of: Any, f_hz: Any,
        b1: Any, z_m: Any, bound: Any = None,
    ) -> None:  # fmt: skip
        import torch

        self.periods, self.pools = periods, materials.m0.shape[1]
        self.pulses, self.of_event = distinct_pulses(seq, field_t)
        if any((p.grad[:, :2] != 0).any() for p in self.pulses):
            raise ValueError(
                "play: exchanging pools under a pulse with an in-plane gradient are not served"
            )
        self.around = [
            (float(p.before_s.sum()), float((p.dt_s - p.before_s).sum()))
            for p in (self.pulses[k] for k in self.of_event)
        ]
        rows = [of.double(), f_hz.double(), b1.double(), z_m.double()]
        if bound is not None:
            rows += [bound[1].double(), bound[2].double()]
        rows, self.row = torch.unique(torch.stack(rows), dim=1, return_inverse=True)
        self.made = [self._made(p, materials, rows, bound) for p in self.pulses]

    def _made(self, pulse: Any, materials: Any, rows: Any, bound: Any) -> tuple[Any, Any]:
        import torch

        n, out = self.pools, []
        for of, f, b1, z, *line in (v.unbind(0) for v in rows.split(_ROWS, 1)):
            of, absorbed = of.long(), torch.zeros_like(f)
            if bound is not None:
                away = pulse.offset_hz - f - line[1]
                absorbed = 4.0 * math.pi**3 * absorption(bound[3], line[0], away)
            turns = [torch.zeros_like(f), torch.zeros_like(f)]
            total = torch.eye(3 * n + 1, dtype=torch.complex128, device=f.device)
            for b, g, dt, before in zip(
                pulse.b_hz, pulse.grad, pulse.dt_s, pulse.before_s, strict=True
            ):
                x = f - pulse.offset_hz + g[2] * z
                a = _generator(materials, of, x, b1 * complex(b).conjugate(), absorbed)
                step = torch.linalg.matrix_exp(a * dt)
                with exact_products(f):
                    total = step @ total
                turns = [turns[0] + x * before, turns[1] + x * (dt - before)]
            # The free precession up to the centre and on from it is the engine's.
            ahead, behind = (torch.exp(2j * math.pi * v)[:, None] for v in turns)
            total[:, :, :n] *= ahead[:, None]
            total[:, :, n : 2 * n] *= ahead[:, None].conj()
            total[:, :n] *= behind[..., None]
            total[:, n : 2 * n] *= behind[..., None].conj()
            out.append(total.to(torch.complex64))
        every = torch.cat(out)
        return every[:, :-1, :-1], every[:, :-1, -1]

    def apply(self, i: int, amp: Any, travel: Any) -> Any:
        import torch

        n, e = self.pools, cmath.exp(1j * self.periods[i]["phase_rad"])
        matrix, grown = self.made[self.of_event[i]]
        a, b, z = amp.unbind(1)
        x = torch.cat((a * e.conjugate(), b.conj() * e, z), 1).permute(
            2, 1, 0
        )  # (spin, 3 P, state)
        with exact_products(x):
            x = matrix[self.row] @ x
        x[:, :, 0] += grown[self.row]
        a, b, z = x.permute(2, 1, 0).split(n, 1)
        return torch.stack((a * e, b.conj() * e, z), 1)


def powers_of(seq: Any, field_t: float) -> list[float]:
    """``int |b|^2 dt`` in Hz^2 s of every pulse in play order."""
    rows = _native.sequence_pulses(seq.native, field_t)
    return [float(((p["re"] ** 2 + p["im"] ** 2) * p["dt_s"]).sum()) for p in rows]


def bound_line(pools: Any, field_t: float) -> tuple[Any, Any]:
    """``(T2 us, centre Hz)`` of the bound pool of a ``CellPools``."""
    return pools.t2_us, pools.ppm * GAMMA_MHZ_T * field_t
