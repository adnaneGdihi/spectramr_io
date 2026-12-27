"""Fresh blood in the slice of a cine: what the blood of the ventricles gives over the same blood at rest, at every
part of the beat (``cine.acquire_cine(inflow=True)``). SIMULATED.

``chamber_flow`` says where the blood was and ``balanced_history`` what the pulses made of it. The ratio multiplies
the cells of the blood in the images that a cine is made of, by either method. ASSUMPTIONS: blood takes the field
and the flip angle of the cell it is seen in on its whole way; it is excited in the slice alone; its velocity adds no
phase; a sequence that is not balanced leaves no transverse magnetisation; blood outside the ventricles, that of the
aorta, is at rest."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np

from spectramr_io.balanced_history import over_rest
from spectramr_io.chamber_flow import chambers
from spectramr_io.heart_rhythm import Heartbeat, contraction, heart_state
from spectramr_io.patient_motion import Physiology, breathing_state
from spectramr_io.pulseq import GAMMA_HZ_PER_T
from spectramr_io.repetition_errors import Waveform
from spectramr_io.running_slice import SliceStates
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_steady import balanced

__all__ = ["Inflow"]

#: Parcels that fill the slice.
_PARCELS = 512
#: Longitudinal relaxation times that a history begins before the scan.
_BEFORE = 6.0
#: Turns per repetition and share of the flip angle below which two cells are one to the blood.
_TURN, _FLIP = 2e-3, 5e-3
#: The part of the gains' change that their modes may leave out, and the modes looked for at first.
_LEFT_OUT, _MODES = 5e-3, 24


class _Train(NamedTuple):
    """The pulses of a history: contraction and height of the heart at each, and those that are asked for."""

    beat: Any
    lift: Any
    wanted: Any
    periodic: bool


class Blood(NamedTuple):
    """The blood of some states for the stepped method: maps of it ``alone``, the ``state`` and pulse of each row
    of whole frames, the pulse of each read, the ``size`` ``(pulse, mode)`` of the gain's modes and what gives them in some cells."""

    alone: list[Any]
    state: Any
    shown: Any
    read: Any
    size: Any
    painted: Callable[[int, Any], Any]

    def of_frames(self, first: int, lines: int) -> Callable[..., Any]:
        """The gain less 1 in the frames, whose reads follow those of ``first`` states without it."""

        def gain(reads: Any, state: int, cells: Any) -> Any:
            if state < first:
                return None
            return self._change(self.shown[reads // lines - first], state - first, cells)

        return gain

    def of_reads(self, reads: Any, state: int, cells: Any) -> Any:
        """The gain in the reads of the scan."""
        return 1 + self._change(self.read[reads], state, cells)

    def _change(self, pulses: Any, state: int, cells: Any) -> Any:
        import torch

        size = self.size[torch.from_numpy(np.asarray(pulses)).to(self.size.device)]
        return size @ self.painted(state, cells)


class Inflow:
    """The blood of one cine whose readouts and then frames are ``of`` the ``states`` ``(breath, contraction)``.
    ``rows`` ``(row, 2)`` are the states and pulses that the frames show, and ``truth`` the row of each frame. The
    gain of a cell at a pulse is 1 and the sum over a few modes of their size at the pulse times their value in
    the cell."""

    def __init__(
        self, seq: Any, scanner: Any, render: Callable[..., Sequence[Any]], physiology: Physiology,
        clock: Heartbeat | None, *, matrix: tuple[int, int], tr_s: float, offset_mm: float,
        times_s: Any, frames_s: Any, share: Any, states: Any, of: Any, threads: int | None,
    ) -> None:  # fmt: skip
        if clock is None:
            raise ValueError("inflow: a heart that does not beat moves no blood")
        self._render, self._maps = render, {}
        rest, full, low = self.render([(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)])
        if "right" not in rest.record.get("heart", {}):
            raise ValueError(
                "inflow: the volume of the ventricles moves the blood; render a heart with "
                "PatientSpec(heart=HeartFunction(...))"
            )
        s = SliceStates(seq, [rest], scanner, matrix, threads, ordered=True, offset_mm=offset_mm)
        self._flat = s.flat and s.rep.step == 0 and not s.rep.spoiled
        if self._flat and s.spread is not None:
            raise ValueError(
                "inflow: a spread of the field within a voxel of a balanced sequence is not in it"
            )
        self._s, self._scanner, self._seq, self._threads = s, scanner, seq, threads
        high = [m.record["lv_centre_mm"][2] - m.record["slice_z_mm"] for m in (rest, low)]
        blood = rest.labels == rest.label_names.index("blood")
        self._t1, self._t2 = (float(getattr(rest, n)[blood][0]) * 1e-3 for n in ("t1_ms", "t2_ms"))
        self._ppm = float(rest.ppm[blood][0])

        # A regular beat is one lap of pulses; else every pulse from long before the scan is followed.
        rr = clock.rr_ms * 1e-3
        laps = round(rr / tr_s)
        lap = _Train(contraction(np.arange(laps) / laps, clock.filling), np.full(laps, high[0]),
                     np.arange(laps), True)  # fmt: skip
        on_lap = lambda cycle: np.round(np.asarray(cycle) * laps).astype(int) % laps  # noqa: E731
        moves = physiology.breathing is not None and abs(high[1] - high[0]) > 1e-6
        self._trains = [lap]
        if clock.regular and not moves:
            read = on_lap(heart_state(times_s, clock, tr_s).cycle)
            true = on_lap(heart_state(frames_s, clock, tr_s).cycle)
        else:
            both = [times_s] if share is not None else [times_s, frames_s]
            pulses, at_pulse = np.unique(np.round(np.concatenate(both) / tr_s).astype(int),
                                   return_inverse=True)  # fmt: skip
            before = math.ceil(_BEFORE * self._t1 / tr_s)
            at = (np.arange(pulses[-1] + 1 + before) - before) * tr_s
            clock = _earlier(clock, -float(at[0]))
            breath = breathing_state(at, physiology.breathing)
            self._trains.append(_Train(heart_state(at, clock, tr_s).contraction,
                                       high[0] + (high[1] - high[0]) * breath, before + pulses, False))  # fmt: skip
            read, true = laps + at_pulse[: len(times_s)], laps + at_pulse[len(times_s) :]
        if share is not None:  # a gated cine's frames are of a regular beat in a breath-hold
            true = on_lap(share)
        if share is None and len(self._trains) > 1:  # nothing asks for the regular beat
            self._trains = self._trains[1:]
            read, true = read - laps, true - laps
        most = max(float(t.beat.max()) for t in self._trains)
        self._chambers = chambers(rest, full, most)
        self.states = [(float(b), float(c)) for b, c in states]
        self._of, self._read = of[: len(read)], read
        self.rows, self.truth = np.unique(np.stack([of[len(read) :], true], 1), axis=0, return_inverse=True)  # fmt: skip
        self.truth = self.truth.reshape(-1)
        self._cells = [_blood(m) for m in self.render(self.states)]
        self._follow()

    def render(self, phases: Sequence[tuple[float, float]]) -> list[Any]:
        """The maps of ``phases``, each rendered once."""
        new = [p for p in dict.fromkeys(phases) if p not in self._maps]
        if new:
            self._maps |= dict(zip(new, self._render(new), strict=True))
        return [self._maps[p] for p in phases]

    def _follow(self) -> None:
        """The modes of all cells that the ventricles hold in one of the states."""
        import torch

        place = torch.unique(torch.cat([v for c in self._cells for v in c]))
        if not len(place):
            raise ValueError("inflow: the slice holds no blood of the ventricles")
        seen, of = self._followed(place)
        self._size, modes = _modes(seen.flatten(1) - 1)
        #: What every mode makes of a kind in either ventricle, and of all else, nothing; of each state, which of
        #: these a cell of the grid is.
        self._modes = torch.cat([modes, modes.new_zeros((len(modes), 1))], 1)
        self._which = of.new_full((len(self.states), math.prod(self._s.shape)), modes.shape[1])
        for which, held in zip(self._which, self._cells, strict=True):
            for i, mine in enumerate(held):
                which[mine] = i * seen.shape[2] + of[torch.searchsorted(place, mine)]

    def _painted(self, state: int, cells: Any = slice(None)) -> Any:
        """``(mode, cell)`` complex64: what every mode makes of ``cells`` of the grid."""
        return self._modes[:, self._which[state, cells]]

    def _alone(self, state: int) -> Any:
        """The maps of a state with nothing but the blood of the ventricles."""
        whole = self._maps[self.states[state]]
        keep = whole.pd.new_zeros(whole.pd.numel())
        for mine in self._cells[state]:
            keep[mine] = 1
        return replace(whole, pd=whole.pd * keep.view_as(whole.pd))

    def _followed(self, place: Any) -> Any:
        """The gain ``(pulse, ventricle, kind)`` complex64 and the kind of each place."""
        import torch

        s, tr = self._s, self._s.rep.tr_s
        larmor = GAMMA_HZ_PER_T * float(self._scanner.field_t)
        hz = self._ppm * 42.577 * float(self._scanner.field_t) + s.fields[0][place].double()
        turns = hz * tr + s.rep.turn
        if self._scanner.concomitant:
            errors = self._scanner.errors or ScannerErrors()
            waves = Waveform(self._seq, s.rep, [v * 1e-6 for v in errors.gradient_delay_us])
            y, x = s.y[place // s.shape[1]], s.x[place % s.shape[1]]
            where = torch.stack([x, y, torch.full_like(x, s.offset)]).double()
            terms = [(a, tau * 1e-3) for a, tau in errors.eddy if a]
            axis = "xyz".index(self._scanner.b0_axis)
            turns = turns + waves.concomitant(where, larmor, axis, terms)[0].mean(0)
        if not self._flat:
            turns = torch.zeros_like(turns)
        rows, of = torch.unique(
            torch.stack([(turns / _TURN).round() * _TURN,
                         (s.fields[1][place].double() / _FLIP).round() * _FLIP]),
            dim=1, return_inverse=True,
        )  # fmt: skip
        t1 = rows.new_full((rows.shape[1],), self._t1)
        t2 = torch.full_like(t1, self._t2 if self._flat else 1e-9)
        flips = s.rep.flip * s.on(s.flips[:, -1])[:, None] * rows[1]
        still = balanced(t1, t2, flips, rows[0], tr)  # (bin, kind)
        width = s.layer * 1e3
        slab = (float(s.z[0]) * 1e3 - 0.5 * width, float(s.z[-1]) * 1e3 + 0.5 * width)
        out = []
        for train in self._trains:
            found = [
                c.track(train.beat, train.lift, slab, _PARCELS) for c in self._chambers.values()
            ]
            gain = torch.ones(
                (len(train.wanted), len(found), len(t1)), dtype=torch.complex64, device=t1.device
            )
            if some := [i for i, t in enumerate(found) if t is not None]:
                level = next(iter(self._chambers.values())).level(train.beat)
                gain[:, some] = over_rest(
                    [found[i] for i in some], level, train.lift, train.wanted, flips=flips,
                    e1=torch.exp(-tr / t1), e2=torch.exp(-tr / t2), turns=rows[0], still=still,
                    low=slab[0], width=width, periodic=train.periodic, threads=self._threads,
                )  # fmt: skip
            out.append(gain)
        return torch.cat(out), of

    def stepped(self, first: int, many: int, reads: Any) -> Blood:
        """What ``play_cine`` takes for ``many`` states from ``first`` on and their ``reads``."""
        mine = self.rows[(self.rows[:, 0] >= first) & (self.rows[:, 0] < first + many)]
        return Blood([self._alone(k) for k in range(first, first + many)], mine[:, 0] - first, mine[:, 1],
                     self._read[reads], self._size, lambda k, cells: self._painted(first + k, cells))  # fmt: skip

    def steady(
        self, still: Any, lines: Any, row: Any, play: Callable[..., Any], batch: int
    ) -> tuple[Any, Any]:
        """``still`` ``(state, coil, ny, nx)`` of blood at rest as the :attr:`rows` have it, and ``lines``
        ``(readout, coil, nx)``, each the ``row`` of its image, with what the blood adds. ``play`` gives the first for
        maps and the gains of their cells."""
        import torch

        on = lambda v: self._s.on(v).long()  # noqa: E731
        modes = self._size.shape[1]
        out, together = still[on(self.rows[:, 0])], max(1, batch // modes)
        for i in range(0, len(self.states), together):
            some = range(i, min(i + together, len(self.states)))
            for k, more in zip(some, play([self._alone(k) for k in some],
                                          [self._painted(k) for k in some]), strict=True):  # fmt: skip
                shown = np.flatnonzero(self.rows[:, 0] == k)
                out[on(shown)] += (self._size[on(self.rows[shown, 1])] @ more.flatten(1)).unflatten(
                    1, more.shape[1:]
                )
                mine = np.flatnonzero(self._of == k)
                size = self._size[on(self._read[mine])]
                lines[on(mine)] += torch.einsum("rm,mcrx->rcx", size, more[:, :, on(row[mine])])
        return out, lines

    def mean(self) -> list[float]:
        """The size of the gain in the cavity of the left ventricle in every frame, its mean."""
        import torch

        out = []
        for state, pulse in self.rows.tolist():
            gain = 1 + self._size[pulse] @ self._painted(state, self._cells[state][0])
            out.append(gain.abs().mean() if len(gain) else gain.abs().sum() + 1)
        found = torch.stack(out).tolist()
        return [found[k] for k in self.truth]


def _modes(change: Any) -> tuple[Any, Any]:
    """``change`` ``(pulse, kind)`` as a product ``(pulse, mode)``, ``(mode, kind)`` of few modes."""
    import torch

    size, many = float(change.norm()), _MODES
    if size == 0:
        return change[:, :1], change[:1]
    while True:
        # The span of random mixtures of the columns, improved once.
        g = torch.Generator().manual_seed(0)
        mix = torch.randn((change.shape[1], min(many, *change.shape)), generator=g)
        span = torch.linalg.qr(change @ mix.to(change))[0]
        span = torch.linalg.qr(change @ (change.mH @ span))[0]
        u, s, v = torch.linalg.svd(span.mH @ change, full_matrices=False)
        left = max(size**2 - float((s.double() ** 2).sum()), 0.0) ** 0.5
        if left <= 0.5 * _LEFT_OUT * size or span.shape[1] == min(change.shape):
            break
        many *= 2
    rest = (
        (s.double() ** 2).flip(0).cumsum(0).flip(0).sqrt()
    )  # what is left without mode i and those after
    keep = max(int((rest > 0.8 * _LEFT_OUT * size).sum()), 1)
    return (span @ u[:, :keep]) * s[:keep], v[:keep]


def _earlier(clock: Heartbeat, seconds: float) -> Heartbeat:
    """``clock`` with the regular beats before its list written out for ``seconds``."""
    if clock.regular:
        return clock
    more = math.ceil(seconds * 1e3 / clock.rr_ms) + 1
    return replace(
        clock, beats_ms=(clock.rr_ms,) * more + clock.beats_ms, before=clock.before + more,
        strengths=clock.strengths and (1.0,) * more + clock.strengths,
        kicks=clock.kicks and (True,) * more + clock.kicks,
    )  # fmt: skip


def _blood(maps: Any) -> list[Any]:
    """The cells with blood of the left and of the right ventricle."""
    import torch

    from spectramr_io.heart_function import wall_radii
    from spectramr_io.lesion_carry import cell_positions

    cells = torch.nonzero((maps.labels == maps.label_names.index("blood")).flatten())[:, 0]
    h, w = maps.pd.shape
    x = cell_positions(w, maps.fov_mm[1], maps.oversample, maps.pd)[cells % w]
    y = cell_positions(h, maps.fov_mm[0], maps.oversample, maps.pd)[cells // w]
    slice_z, heart = maps.record["slice_z_mm"], maps.record["heart"]
    cx, cy, cz = maps.record["lv_centre_mm"]
    inner = wall_radii(heart, "now", torch.atan2(y - cy, x - cx), slice_z - cz)[0]
    left = torch.hypot(x - cx, y - cy) <= inner
    (cx, cy, cz), (a, b, long) = heart["right"]["centre_mm"], heart["right"]["now_mm"]
    beside = ~left & (((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 <= 1 - ((slice_z - cz) / long) ** 2)
    return [cells[left], cells[beside]]
