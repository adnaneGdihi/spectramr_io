r"""The states of a sequence carried through spins that have pools and may move: the engine of
``spin_play``. SIMULATED.

It follows the state graph of ``kernels/sequence`` in torch, on the device of the maps. A **spin** is one set
of tissue, place along z and velocity; a **column** is the spins of one place in the plane, its bins along z and
its families of compartments; a **cell** reads a column. The magnetisation at ``r`` is
``sum_K F_K exp(-2 pi i K.r)`` with ``r`` the place the spin has now, so for a way ``u(t)`` that ends at ``U``

.. math:: F_{K+q} = F_K\, e^{2\pi i\,((K+q)\cdot U - \int g\cdot u\,dt)}

over a period, and a spin that takes the state of the one behind it needs no other phase.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products
from spectramr_io.spin_exchange import Materials, exponent, pieces_of
from spectramr_io.spin_travel import Cells

__all__ = ["Part", "Sheet", "run", "turned"]

#: Slots of a state: F_K, F_-K and Z_K.
_B, _Z = 1, 2
#: Phase factors ``(sample, cell)`` made at once, and kept between readouts that see the same.
_AT_ONCE, _KEPT = 1 << 24, 1 << 27


def turned(turns: Any) -> Any:
    """``exp(-2 pi i turns)`` as complex64."""
    import torch

    angle = (-2.0 * math.pi * (turns - turns.round())).float()
    return torch.polar(torch.ones_like(angle), angle)


@dataclass(frozen=True)
class Sheet:
    """The readouts: the cells of the object ``shape``, its field of view in m, the thickness of a bin in m
    and the scale of the transform."""

    shape: tuple[int, int]
    fov_m: tuple[float, float]
    bin_m: float
    scale: float

    def response(self, k: Any) -> Any:
        """``(..., )`` weight of the coherences ``k`` ``(..., 3)`` cycles/m, as ``Grid::response``."""
        import torch

        half = [0.5 * n / f * (1 + 1e-9) for n, f in zip(self.shape, self.fov_m, strict=True)]
        inside = (k[..., 0].abs() <= half[1]) & (k[..., 1].abs() <= half[0])
        return torch.sinc(k[..., 2] * self.bin_m) * inside


@dataclass(frozen=True)
class Part:
    """Spins that are played together: ``of`` ``(spin,)`` their material and ``weight`` ``(spin,)`` their share of a
    column, ``bins`` a column long, the columns first; what follows them is upstream and is not read.
    ``travel`` (``spin_travel``) says where they are and ``pulses`` (``spin_pulses``) turns them."""

    materials: Materials
    of: Any
    weight: Any
    bins: int
    pulses: Any
    travel: Any
    label: Any = None


def _signed(keys: Any, src: Any, slot: Any) -> Any:
    return keys[src, :3] * (1.0 - 2.0 * (slot == _B).double())[:, None]


class _Player:
    def __init__(
        self, seq: Any, graph: tuple, starts: list[float], part: Part, sheet: Sheet, out: Any
    ):
        self.seq, self.part, self.sheet, self.out = seq, part, sheet, out
        self.periods, self.readouts = graph
        self.starts = starts
        self.kept: dict[Any, Any] = {}
        self.held = 0
        self.inside: list[list[int]] = [[] for _ in self.periods]
        for i, r in enumerate(self.readouts):
            self.inside[r["period"]].append(i)
        self.begins = np.cumsum([0, *(len(r["t_s"]) for r in self.readouts)]).tolist()
        self.single = part.materials.alike()

    def on(self, v: Any) -> Any:
        import torch

        return torch.as_tensor(np.asarray(v), device=self.out.device)

    def run(self, taken: list[bool] | None) -> None:
        import torch

        part, m = self.part, self.part.materials
        amp = torch.zeros(
            (1, 3, *m.m0.shape[1:], len(part.of)), dtype=torch.complex64, device=self.out.device
        )
        amp[0, _Z] = m.m0[part.of].mT.to(amp.dtype)
        for i in range(len(self.periods)):
            amp = self._arrived(i, amp)
            amp = part.pulses.apply(i, amp, part.travel)
            for r in self.inside[i]:
                if (taken is None or taken[r]) and len(self.readouts[r]["sees"]):
                    self._read(i, r, amp)
            if i + 1 < len(self.periods):
                amp = self._advanced(i, amp)

    def _arrived(self, i: int, amp: Any) -> Any:
        """``amp`` with what came into the window since the last pulse."""
        import torch

        travel = self.part.travel
        if (fresh := travel.fresh(i)) is not None:
            amp = torch.where(fresh, amp[..., travel.upstream], amp)
        return amp

    def _free(self, i: int) -> tuple[float, float]:
        """From the centre of pulse ``i`` to its end, and from there to the start of the next."""
        after = self.part.pulses.around[i][1]
        ahead = self.part.pulses.around[i + 1][0] if i + 1 < len(self.periods) else 0.0
        left = self.periods[i]["dt_s"] - after - ahead
        if left < -1e-9:
            raise ValueError(f"play: RF pulses {i} and {i + 1} overlap")
        return after, max(left, 0.0)

    def _advanced(self, i: int, amp: Any) -> Any:

        p, part, m = self.periods[i], self.part, self.part.materials
        routes = p["routes"]
        bt, keys = np.asarray(p["bt"]), self.on(p["keys"])
        dt, held = p["dt_s"], int(routes[:, 2].max(initial=0)) + 1
        next_ = amp.new_zeros((held, *amp.shape[1:]))
        moved, hz, cut = part.travel.moved(i), part.travel.hz(i), None

        def pieces() -> Any:
            nonlocal cut
            cut = cut or pieces_of(self.seq, self.starts[i], dt, m.fastest)
            return cut

        for stored in (False, True):
            some = np.flatnonzero((routes[:, 1] == _Z) == stored)
            if not len(some):
                continue
            src, slot, dst, to = self.on(routes[some]).unbind(1)
            k = _signed(keys, src, slot)
            x = m.carried(amp[src, slot], part.of, self._free(i)[1], stored, bt[some], k, pieces)
            turns = None
            if moved is not None:
                end = k if stored else k + self.on(p["q"])
                with exact_products(end):
                    turns = -(end @ moved[0].mT)
                turns = turns if stored else turns + moved[1]
            if hz is not None and not stored:
                turns = hz * dt if turns is None else turns + hz * dt
            if turns is not None:
                x = x * turned(turns if turns.ndim == 2 else turns[None])[:, None]
            # Each slot once at a time: a sum in a fixed order on every device.
            place = routes[some, 2] * 3 + routes[some, 3]
            order = np.argsort(place, kind="stable")
            rank = np.empty(len(place), int)
            rank[order] = np.arange(len(place)) - np.searchsorted(place[order], place[order])
            for turn in range(rank.max() + 1):
                now = self.on(np.flatnonzero(rank == turn))
                next_[dst[now], to[now]] += x[now]
        next_[0, _Z] += m.between(self._free(i)[1])[2][part.of].mT.to(next_.dtype)
        label = part.label
        came = None if label is None or label.control else m.delivered(self.starts[i], dt, label)
        if came is not None:
            next_[0, _Z] += came[part.of].mT.to(next_.dtype)
        next_[0, _B] = next_[0, 0]  # the zero state is its own mirror
        return next_

    def _read(self, i: int, index: int, amp: Any) -> None:
        import torch

        r, part, cells = self.readouts[index], self.part, self.part.travel.cells(i, index)
        m, sheet = part.materials, self.sheet
        q, t = self.on(r["q"]), self.on(r["t_s"])
        state, slot = self.on(r["sees"]).unbind(1)
        k, own, tau = self.on(r["k"]), self.on(r["own"]), self.on(r["tau_s"])
        a, since = amp[state, slot], part.pulses.around[i][1]
        bt = np.asarray(r["bt"])
        if m.together(bt):  # up to the middle of the readout, where the weighting is taken
            half = float(r["t_s"][len(r["t_s"]) // 2])
            a = m.carried(a, part.of, half - since, False, bt, k,
                          lambda: pieces_of(self.seq, self.starts[i], half, m.fastest))  # fmt: skip
            since = half
        elif m.largest:
            a = a * torch.exp(-exponent(self.on(bt), m.d)).float()[:, part.of].mT
        if self.single:
            a = a.sum(1, keepdim=True)
        read = len(part.of) if part.travel.upstream is None else len(part.weight)
        a = a[..., :read] * part.weight
        if part.bins > 1:
            if float(np.ptp(r["q"][:, 2])) > 1e-3:
                raise ValueError(
                    "play: a readout along z of a slice cut into bins is not served; use play_volume"
                )
            a = a * turned((k[:, 2] + q[0, 2])[:, None] * part.travel.z_m(i)[:read])[:, None]
            a = a.unflatten(2, (-1, part.bins)).sum(3)
        weight = sheet.response(own[:, None] + q).float() * sheet.scale
        demodulate = complex(np.exp(1j * (0.5 * math.pi - r["phase_rad"])))
        first = self.begins[index]
        to = self.out[:, first : first + len(t)]
        size, count = max(1, _AT_ONCE // len(t)), len(cells.pd)
        same = (
            [None]
            if cells.t2_prime is None and cells.spread is None
            else np.unique(r["tau_s"]).tolist()
        )
        for begin in range(0, count, size):
            some = slice(begin, min(count, begin + size))
            with exact_products(k):
                turns = (k + q[0]) @ cells.xyz[some].mT
            turns = turns + tau[:, None] * cells.hz[some]
            seen = turned(turns) * cells.pd[some] * demodulate
            for pool in range(a.shape[1]):
                wave = self._wave(i, index, cells, some, pool, since)
                lit = a[:, pool, cells.column[some]] * seen
                for echo in same:
                    mine = slice(None) if echo is None else tau == echo
                    here = wave if echo is None else wave * _dephased(cells, some, echo + t)
                    each = (lit[mine][:, None] * cells.coils[:, some]).flatten(0, 1)
                    with exact_products(each):
                        got = (each @ here.mT).unflatten(0, (-1, len(cells.coils)))
                    to += (got * weight[mine][:, None]).sum(0)

    def _wave(self, i: int, index: int, cells: Cells, some: slice, pool: int, since: float) -> Any:
        """``(sample, cell)``: how the samples see what the first one would, phase, decay and exchange."""
        r = self.readouts[index]
        q, way = np.asarray(r["q"]), self.part.travel.during(i, index)
        key = ((q - q[0]).tobytes(), np.asarray(r["t_s"]).tobytes(), since, some.start, pool)
        if way is None and key in self.kept:
            return self.kept[key]
        t = self.on(r["t_s"])
        hz = cells.hz[some] if cells.carried is None else cells.hz[some] + cells.carried[some]
        step = self.on(q - q[0])
        with exact_products(step):
            turns = step @ cells.xyz[some].mT + t[:, None] * hz
            if cells.before is not None:
                turns = turns + cells.before[some]
            if way is not None:
                turns = turns + self.on(way) @ cells.features[some].mT
        columns = self.part.of[:: self.part.bins][cells.column[some]]
        left = self.part.materials.seen(t - since)[..., pool].to(self.out.dtype)
        wave = turned(turns) * left[:, columns]
        if way is None and self.held + wave.numel() <= _KEPT:
            self.kept[key] = wave
            self.held += wave.numel()
        return wave


def _dephased(cells: Cells, some: slice, total: Any) -> Any:
    """``(sample, cell)`` real: what the spread of frequencies leaves ``total`` s from the echo."""
    import torch

    left = torch.ones((), device=total.device)
    if cells.t2_prime is not None:
        left = torch.exp(-total.abs()[:, None] / cells.t2_prime[some]).float()
    if cells.spread is not None:
        for v in cells.spread[:, some]:
            left = left * torch.sinc(v * total[:, None]).float()
    return left


def run(
    seq: Any, graph: tuple, starts: list[float], part: Part, sheet: Sheet, out: Any,
    taken: list[bool] | None = None,
) -> None:  # fmt: skip
    """Adds the samples of ``part`` to ``out`` ``(coil, sample)``. ``graph`` is ``_native.sequence_states`` of the
    plan, ``starts`` the time of every pulse in s
    and ``taken`` one bool per readout, or None for all."""
    _Player(seq, graph, starts, part, sheet, out).run(taken)
