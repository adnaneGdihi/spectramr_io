"""Fresh blood in the slice of a cine: what the blood of the ventricles gives over the same blood at rest, at every
part of the beat (``cine.acquire_cine(inflow=True)``). SIMULATED.

``chamber_flow`` says where the blood was and ``balanced_history`` what the pulses made of it. The ratio multiplies
the cells of the blood in the images that a cine is made of, by either method. ASSUMPTIONS: blood takes the field
and the flip angle of the cell it is seen in on its whole way; it is excited in the slice alone; its velocity adds no
phase; a sequence that is neither balanced nor RF-spoiled leaves no transverse magnetisation; blood outside the ventricles, that of the
aorta, is at rest.

Muscle that the shortening of the ventricle moves through the slice (``wall_history=True``) goes the same way, with the
relaxation times of the tissue it is seen as: a column of the wall is of one tissue."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np

from spectramr_io.balanced_history import over_rest
from spectramr_io.chamber_flow import chambers, muscle
from spectramr_io.cine_pulses import Train, beat, earlier, nearest, pulses_of
from spectramr_io.dispatch import exact_products
from spectramr_io.heart_rhythm import Heartbeat, heart_state
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.patient_motion import Physiology, breathing_state
from spectramr_io.patient_twin import LESION_LABELS
from spectramr_io.pulseq import GAMMA_HZ_PER_T
from spectramr_io.repetition_errors import Waveform
from spectramr_io.running_slice import SliceStates
from spectramr_io.scanner_errors import ScannerErrors
from spectramr_io.scanner_steady import balanced, coherences
from spectramr_io.tissue_maps import total_ppm
from spectramr_io.tissue_ops import tissue_mask

__all__ = ["Inflow"]

#: Parcels that fill the slice.
_PARCELS = 512
#: Longitudinal relaxation times that a history begins before the scan.
_BEFORE = 6.0
#: Turns per repetition and share of the flip angle below which two cells are one to the blood.
_TURN, _FLIP = 2e-3, 5e-3
#: The part of the gains' change that their modes may leave out, and the modes looked for at first.
_LEFT_OUT, _MODES = 5e-3, 24
#: Phases that a repetition may leave in RF-spoiled blood, which are followed: of a spoiler of ``_SPREAD`` turns or more across
#: the slice, and of a weaker one. Between ``_FINE`` cells are told apart.
_PHASES, _SPREAD, _FINE = (16, 64), 3.0, 64
#: Signal of a coherence other than the first, over that of the first, from which on a sample must not see it:
#: 1.5 turns across a slice leave 0.21, 2.5 leave 0.13 and whole turns nothing.
_OTHER = 0.15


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
        with exact_products(size):
            return size @ self.painted(state, cells)


class _Moving(NamedTuple):
    """What moves through the slice together: its ``labels``, its ``chambers`` by name, from the maps at rest and at
    end-systole and the strongest contraction, and its ``cells`` in some maps by the same names."""

    labels: tuple[str, ...]
    chambers: Callable[[Any, Any, float], dict[str, Any]]
    cells: Callable[[Any], dict[str, Any]]


class Inflow:
    """The ``blood`` and the muscle of the ``wall`` of one cine whose readouts and then frames are ``of`` the ``states``
    ``(breath, contraction)``.
    ``rows`` ``(row, 2)`` are the states and pulses that the frames show, and ``truth`` the row of each frame. The
    gain of a cell at a pulse is 1 and the sum over a few modes of their size at the pulse times their value in
    the cell."""

    def __init__(
        self, seq: Any, scanner: Any, render: Callable[..., Sequence[Any]], physiology: Physiology,
        clock: Heartbeat | None, *, matrix: tuple[int, int], tr_s: float, offset_mm: float,
        times_s: Any, frames_s: Any, share: Any, gate_s: float, states: Any, of: Any, threads: int | None,
        blood: bool = True, wall: bool = False,
    ) -> None:  # fmt: skip
        what, stuff = ("inflow", "blood") if blood else ("wall_history", "muscle")
        moving = [_BLOOD] * blood + [_MUSCLE] * wall
        if clock is None:
            raise ValueError(f"{what}: a heart that does not beat moves no {stuff}")
        self._render, self._maps = render, {}
        rest, full, low = self.render([(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)])
        if "right" not in rest.record.get("heart", {}):
            raise ValueError(
                f"{what}: the volume of the ventricles moves the {stuff}; render a heart with "
                "PatientSpec(heart=HeartFunction(...))"
            )
        s = SliceStates(seq, [rest], scanner, matrix, threads, ordered=True, offset_mm=offset_mm)
        self._flat = s.flat and s.rep.step == 0 and not s.rep.spoiled
        if self._flat and s.spread is not None:
            raise ValueError(
                f"{what}: a spread of the field within a voxel of a balanced sequence is not in it"
            )
        #: RF-spoiled: what is transverse is followed, and every cell has the phase its place gives it.
        self._cycled = not self._flat and s.rep.step != 0 and not s.rep.spoiled
        self._s, self._scanner, self._seq, self._threads = s, scanner, seq, threads
        turns = abs(float(s.rep.q[2])) * float(rest.slice_mm) * 1e-3
        self._phases = _PHASES[turns < _SPREAD]
        if self._cycled:
            self._one_coherence(what)
        high = [m.record["lv_centre_mm"][2] - m.record["slice_z_mm"] for m in (rest, low)]
        labels = [name for one in moving for name in one.labels]
        held = [m.t1_ms[tissue_mask(m, *labels)] for m in (rest, full, low)]
        longest = max((float(v.max()) for v in held if len(v)), default=1e3) * 1e-3

        height = (high[0], high[1] - high[0])
        before = math.ceil(_BEFORE * longest / tr_s)
        rr = clock.rr_ms * 1e-3
        moves = physiology.breathing is not None and abs(height[1]) > 1e-6
        # A pulse on the R wave is one of the beat that begins.
        since = np.mod(heart_state(times_s, clock, tr_s).cycle + 1e-9, 1.0) * rr
        late = np.append((since - since[0]) / tr_s, rr / tr_s)
        alike = clock.regular and not moves and np.abs(late - np.round(late)).max() < 1e-5
        if alike and not self._cycled:
            # Every beat has its pulses at the same times, so one that repeats has them all.
            shown = (
                np.mod(heart_state(frames_s, clock, tr_s).cycle, 1.0) if share is None else share
            )
            train, row = beat(
                clock,
                tr_s,
                since[0],
                before,
                height[0],
                np.append(since, shown * rr),
            )
            self._trains, read, true = [train], row[: len(since)], row[len(since) :]
        else:
            at, wanted = pulses_of(times_s, tr_s, before)
            clock = earlier(clock, -float(at[0]))
            lift = height[0] + height[1] * breathing_state(at, physiology.breathing)
            if share is None:
                wanted = np.append(wanted, nearest(np.interp(frames_s, at, np.arange(len(at)))))
            kept, row = np.unique(wanted, return_inverse=True)
            level = heart_state(at, clock, tr_s).contraction
            self._trains = [Train(level, lift, kept, False, before)]
            read, true = row[: len(times_s)], row[len(times_s) :]
            if share is not None:  # a gated cine's frames are of a regular beat in a breath-hold
                train, row = beat(
                    clock, tr_s, gate_s, before, height[0], share * rr, not self._cycled
                )
                self._trains.append(train)
                true = len(kept) + row
        most = max(float(t.beat.max()) for t in self._trains)
        self._groups = [one.chambers(rest, full, most) for one in moving]
        self.states = [(float(b), float(c)) for b, c in states]
        self._of, self._read = of[: len(read)], read
        self.rows, self.truth = np.unique(np.stack([of[len(read) :], true], 1), axis=0, return_inverse=True)  # fmt: skip
        self.truth = self.truth.reshape(-1)
        self._cells = [
            {name: at for one in moving for name, at in one.cells(m).items()}
            for m in self.render(self.states)
        ]
        self._follow()

    def _one_coherence(self, what: str) -> None:
        """Refuses a sequence whose samples see more than the first coherence: the gain is that of the first."""
        s, orders = self._s, np.array([-1, 1])
        tips = np.sin(s.rep.flip * s.flips[:, -1])
        size = [abs(complex((s.share(int(n)) * tips).sum())) for n in (0, *orders)]
        if (s.seen(orders) & (np.asarray(size[1:]) > _OTHER * size[0])).any():
            raise ValueError(
                f"{what}: the spoiler of this RF-spoiled sequence is too weak: the readout sees more than one coherence. "
                "Give it one turn, or two and more, across the slice, or two or more cycles per pixel along the readout"
            )

    def render(self, phases: Sequence[tuple[float, float]]) -> list[Any]:
        """The maps of ``phases``, each rendered once."""
        new = [p for p in dict.fromkeys(phases) if p not in self._maps]
        if new:
            self._maps |= dict(zip(new, self._render(new), strict=True))
        return [self._maps[p] for p in phases]

    def _follow(self) -> None:
        """The modes of all cells that the ventricles or their wall hold in one of the states."""
        import torch

        some, seen, first = next(iter(self._cells[0].values())), [], 0
        #: Of each state, which column of the modes a cell of the grid has: all that does not move has the last, nothing.
        self._which = some.new_full((len(self.states), math.prod(self._s.shape)), -1)
        for group in self._groups:
            # Each cell of each state has its own: the field of the tissue moves with the body.
            held = [torch.cat([cells[name] for name in group]) for cells in self._cells]
            place = torch.unique(torch.cat(held))
            if not len(place):  # a slice beyond the ventricles, as the last of a stack
                continue
            maps = list(zip(self.render(self.states), held, strict=True))
            ppm = torch.cat([total_ppm(m).flatten()[c] for m, c in maps])
            times = [
                torch.cat([getattr(m, n).flatten()[c] for m, c in maps]) for n in ("t1_ms", "t2_ms")
            ]
            gain, of = self._followed(
                group, place, torch.searchsorted(place, torch.cat(held)), ppm, times
            )
            seen.append(gain.flatten(1))
            many = gain.shape[2] // self._phases * _FINE if self._cycled else gain.shape[2]
            kinds = iter(of.split([len(cells[name]) for cells in self._cells for name in group]))
            for which, cells in zip(self._which, self._cells, strict=True):
                for i, name in enumerate(group):
                    which[cells[name]] = first + i * many + next(kinds)
            first += len(group) * many
        if not seen:  # nothing changes
            pulses = sum(len(t.wanted) for t in self._trains)
            self._size = torch.zeros((pulses, 1), dtype=torch.complex64, device=some.device)
            self._modes = self._size[:1]
            return
        self._size, modes = _modes(torch.cat(seen, 1) - 1)
        if self._cycled:
            modes = self._over_cells(modes.unflatten(1, (-1, self._phases))).flatten(1)
        #: What every mode makes of a kind in its chamber, and of all else, nothing.
        self._modes = torch.cat([modes, modes.new_zeros((len(modes), 1))], 1)

    def _painted(self, state: int, cells: Any = slice(None)) -> Any:
        """``(mode, cell)`` complex64: what every mode makes of ``cells`` of the grid."""
        return self._modes[:, self._which[state, cells]]

    def _alone(self, state: int) -> Any:
        """The maps of a state with nothing but what moves through the slice."""
        whole = self._maps[self.states[state]]
        keep = whole.pd.new_zeros(whole.pd.numel())
        for mine in self._cells[state].values():
            keep[mine] = 1
        return replace(whole, pd=whole.pd * keep.view_as(whole.pd))

    def _over_cells(self, modes: Any) -> Any:
        """``modes`` ``(..., phase)`` at the finer phases, each the mean over the phases within one cell."""
        import torch

        order = torch.fft.fftfreq(self._phases, 1 / self._phases, dtype=torch.float64)
        # The phases in the middle of a cell are its own; the gradients spread it by q times its size.
        kept = np.prod([np.sinc(order.numpy() * float(q) * c)
                        for q, c in zip(self._s.rep.q, self._s.cell, strict=False)], 0)  # fmt: skip
        kept[self._phases // 2] = 0  # an order of either sign
        at = torch.arange(_FINE, dtype=torch.float64) / _FINE
        back = torch.polar(
            torch.from_numpy(kept)[:, None] / self._phases, 2 * math.pi * order[:, None] * at
        )
        with exact_products(modes):
            return torch.fft.fft(modes) @ back.to(modes)

    def _followed(self, group: dict[str, Any], place: Any, cell: Any, ppm: Any, times: Any) -> Any:
        """The gain ``(pulse, chamber, kind)`` complex64 in the chambers of a ``group`` and the kind of each ``cell``,
        one of ``place``, with the shift ``ppm`` and the relaxation ``times`` T1 and T2 in ms."""
        import torch

        s, tr = self._s, self._s.rep.tr_s
        larmor = GAMMA_HZ_PER_T * float(self._scanner.field_t)
        turns = s.fields[0][place].double() * tr + s.rep.turn
        if self._scanner.concomitant:
            errors = self._scanner.errors or ScannerErrors()
            waves = Waveform(self._seq, s.rep, [v * 1e-6 for v in errors.gradient_delay_us])
            y, x = s.y[place // s.shape[1]], s.x[place % s.shape[1]]
            where = torch.stack([x, y, torch.full_like(x, s.offset)]).double()
            terms = [(a, tau * 1e-3) for a, tau in errors.eddy if a]
            axis = "xyz".index(self._scanner.b0_axis)
            turns = turns + waves.concomitant(where, larmor, axis, terms)[0].mean(0)
        turns = turns[cell] + ppm.double() * GAMMA_MHZ_T * float(self._scanner.field_t) * tr
        place = place[cell]
        if self._cycled:
            q = s.rep.q
            turns = turns + q[0] * s.x[place % s.shape[1]] + q[1] * s.y[place // s.shape[1]]
        elif not self._flat:
            turns = torch.zeros_like(turns)
        flip = (s.fields[1][place].double() / _FLIP).round() * _FLIP
        times = [v.double() for v in times]
        if self._cycled:
            own, of = torch.unique(torch.stack([flip, *times]), dim=1, return_inverse=True)
            of = of * _FINE + (turns * _FINE).round().long() % _FINE
            phase = torch.arange(self._phases, dtype=own.dtype, device=own.device) / self._phases
            many = own.shape[1]
            rows = torch.cat([phase.repeat(many)[None], own.repeat_interleave(self._phases, 1)])
        else:
            rows, of = torch.unique(
                torch.stack([(turns / _TURN).round() * _TURN, flip, *times]),
                dim=1,
                return_inverse=True,
            )
        t1, t2 = rows[2:] * 1e-3
        if not (self._flat or self._cycled):
            t2 = torch.full_like(t1, 1e-9)
        # The slice drops bins without a flip; blood goes through them all the same.
        at = np.round((s.z - s.z[0]) / s.layer).astype(int)
        profile = np.zeros(at[-1] + 1)
        profile[at] = s.flips[:, -1]
        flips = s.rep.flip * s.on(profile)[:, None] * rows[1]
        if self._cycled:
            one = flips[:, :: self._phases]
            same = (v[:: self._phases].repeat(len(one)) for v in (t1, t2))
            still = coherences(s.rep, *same, one.flatten(), lambda order: order == 0)[1][0]
            still = still.view_as(one).repeat_interleave(self._phases, 1)
        else:
            still = balanced(t1, t2, flips, rows[0], tr)  # (bin, kind)
        width = s.layer * 1e3
        slab = (float(s.z[0]) * 1e3 - 0.5 * width, float(s.z[-1]) * 1e3 + 0.5 * width)
        out = []
        for train in self._trains:
            found = [c.track(train.beat, train.lift, slab, _PARCELS) for c in group.values()]
            gain = torch.ones(
                (len(train.wanted), len(found), len(t1)), dtype=torch.complex64, device=t1.device
            )
            if some := [i for i, t in enumerate(found) if t is not None]:
                level = next(iter(group.values())).level(train.beat)
                gain[:, some] = over_rest(
                    [found[i] for i in some], level, train.lift, train.wanted, flips=flips,
                    e1=torch.exp(-tr / t1), e2=torch.exp(-tr / t2), turns=rows[0], still=still,
                    low=slab[0], width=width, periodic=train.periodic, threads=self._threads,
                    **self._spoiler(train),
                )  # fmt: skip
            out.append(gain)
        return torch.cat(out), of

    def _spoiler(self, train: Train) -> dict[str, Any]:
        """What turns the blood of ``train`` beside its cells' phases."""
        if not self._cycled:
            return {}
        rep, late = self._s.rep, np.arange(len(train.beat)) - train.first
        grown = np.asarray([float(rep.step * int(n) % 1) for n in late])
        # The gradient acts at its own time, between the heights at the two pulses.
        early = float(rep.m1[2]) / rep.tr_s
        return {"grown": grown, "spoil": (early * 1e-3, (float(rep.q[2]) - early) * 1e-3)}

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
                with exact_products(out):
                    out[on(shown)] += (
                        self._size[on(self.rows[shown, 1])] @ more.flatten(1)
                    ).unflatten(1, more.shape[1:])
                mine = np.flatnonzero(self._of == k)
                size = self._size[on(self._read[mine])]
                with exact_products(out):
                    lines[on(mine)] += torch.einsum("rm,mcrx->rcx", size, more[:, :, on(row[mine])])
        return out, lines

    def mean(self, chamber: str) -> list[float] | None:
        """The size of the gain in the cells of a ``chamber`` (``left``, ``right``, ``wall``) in every frame, its mean;
        None if it is not followed."""
        import torch

        if chamber not in self._cells[0]:
            return None
        out = []
        for state, pulse in self.rows.tolist():
            with exact_products(self._size):
                gain = 1 + self._size[pulse] @ self._painted(state, self._cells[state][chamber])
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
        with exact_products(change):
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
    with exact_products(change):
        return (span @ u[:, :keep]) * s[:keep], v[:keep]


def _blood(maps: Any) -> dict[str, Any]:
    """The cells with blood of the left and of the right ventricle."""
    import torch

    from spectramr_io.heart_function import wall_radii
    from spectramr_io.lesion_carry import cell_positions

    cells = torch.nonzero(tissue_mask(maps, "blood").flatten())[:, 0]
    h, w = maps.pd.shape
    x = cell_positions(w, maps.fov_mm[1], maps.oversample, maps.pd)[cells % w]
    y = cell_positions(h, maps.fov_mm[0], maps.oversample, maps.pd)[cells // w]
    slice_z, heart = maps.record["slice_z_mm"], maps.record["heart"]
    cx, cy, cz = maps.record["lv_centre_mm"]
    inner = wall_radii(heart, "now", torch.atan2(y - cy, x - cx), slice_z - cz)[0]
    left = torch.hypot(x - cx, y - cy) <= inner
    (cx, cy, cz), (a, b, long) = heart["right"]["centre_mm"], heart["right"]["now_mm"]
    beside = ~left & (((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 <= 1 - ((slice_z - cz) / long) ** 2)
    return {"left": cells[left], "right": cells[beside]}


def _wall(maps: Any) -> dict[str, Any]:
    """The cells of the wall."""
    return {"wall": tissue_mask(maps, *_MUSCLE.labels).flatten().nonzero()[:, 0]}


_BLOOD = _Moving(("blood",), chambers, _blood)
_MUSCLE = _Moving(
    ("myocardium", *LESION_LABELS["infarct"]), lambda *at: {"wall": muscle(*at)}, _wall
)
