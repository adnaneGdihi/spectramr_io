r"""Arteries that widen with every beat, in the flow of a slab. SIMULATED.

The lumen that is drawn is the diastolic one. At the share ``c`` of a beat its radius is ``R (1 + e h(c))``:
``e`` the strain of the diameter and ``h`` a curve between 0 and 1 (:func:`distension`). The object grid
stays; the blood that an artery takes up lies in the cells around it, ring by ring, as a share of each:

* its volume is ``(1 + e h)^2 - 1`` of the lumen, exactly, whatever the size of the cells;
* a cell of a ring holds the share ``b`` of blood, which moves, and ``1 - b`` of its tissue, which does not.
  The tissue that gives way is lost, not pushed outwards (ASSUMPTION);
* the parabola or plug is stretched over the wider lumen. The waveform keeps its volume flow where the
  table gives it, in the middle layer or at the start of a net. Along the vessel the flow falls by what
  the wall takes up on the way, ``d(area)/dt`` times the way;
* blood keeps its place between axis and wall while the wall moves, and its history follows that.

In an irregular rhythm the curve follows the systole and diastole of the real beat, and the strain is that of a
regular beat times the stroke (ASSUMPTION), so that a weak beat widens the artery less.

The radial speed of the wall, below 1 cm/s, gives no velocity phase.

**Strains** of the diameter (:data:`STRAIN`). Abdominal aorta: 6.2 % (doi:10.1016/j.ijcrp.2026.200685; 8.7 %
below 30 years, 3.9 % above 50). Common carotid: 15.1 % of the area (doi:10.1002/jmri.20257, as
reported in doi:10.1007/s10237-026-02103-4). Middle cerebral artery: 2.58 % of the area at 7 T, 1.3 % of the
diameter (doi:10.1159/000446397). The other arteries of the brain: 4.20 % of the volume of normal ones in 4-D CT,
2.1 % of the diameter if their length stays (doi:10.1161/STROKEAHA.111.626846, abstract). The end of the internal
carotid alone moves far more in phase contrast, its area by 0.31 of the mean at 3 T (doi:10.1161/JAHA.120.016883) and
0.21 at 7 T (doi:10.1007/s12021-021-09526-7); those are not used. ``Walls(seed=)`` draws each strain within the
spread between the people of these studies, which holds the error of the measurement too. ASSUMPTIONS: shares are of
the least lumen, which the sources of the first two do not say; that of the aorta is uniform between the means of
its two age groups, the others are log-normal, cut 2.5 standard deviations above the median, with the mean and
the spread of their study; veins and heart chambers
have none; the
curve ``h``: a squared sine up to its top at 0.3 of the beat, then an exponential fall with a time
constant of 0.35 of the beat.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

import numpy as np

from spectramr_io.beat_ways import BeatClock
from spectramr_io.heart_rhythm import END_SYSTOLE, _beats
from spectramr_io.wall_history import Drift

__all__ = ["STRAIN", "Wall", "Walls", "distension", "filled", "with_walls"]

#: Share of the beat at which an artery is widest, and the time constant of its fall.
_TOP, _FALL = 0.3, 0.35
#: Most rings of cells an artery may take up.
_RINGS = 6
#: What a cell is: lumen, tissue that gives way, or the blood in its place.
LUMEN, TISSUE, TAKEN = 0, 1, 2
_MAPS = ("t1_ms", "t2_ms", "pd", "adc", "ppm")


def distension(cycle: Any) -> tuple[np.ndarray, np.ndarray]:
    """``h`` at the shares ``cycle`` of a beat and its slope per beat."""
    c = np.mod(np.asarray(cycle, dtype=np.float64), 1.0)
    low = math.exp(-(1 - _TOP) / _FALL)
    fall = np.exp(-(c - _TOP) / _FALL)
    up = c < _TOP
    value = np.where(up, np.sin(math.pi * c / 2 / _TOP) ** 2, (fall - low) / (1 - low))
    rise = math.pi / 2 / _TOP * np.sin(math.pi * c / _TOP)
    return value, np.where(up, rise, -fall / _FALL / (1 - low))


#: Mean and standard deviation of the change of the area over a beat.
_MCA, _BRAIN, _CAROTID = (0.0258, 0.024), (0.0420, 0.0204), (0.151, 0.051)
_AREA = {
    "common_carotid": _CAROTID, "circle_of_willis": _BRAIN, "anterior_cerebral": _BRAIN,
    "middle_cerebral_left": _MCA, "middle_cerebral_right": _MCA,
}  # fmt: skip
#: Standard deviations of the logarithm above the median beyond which nothing is drawn. ASSUMPTION: the area of a
#: middle cerebral artery then grows by 17 % at most, of the others of the brain by 13 %, of a carotid by 34 %.
_MOST = 2.5
#: Strain of the aorta above 50 and below 30 years.
_AORTA = (0.039, 0.087)
#: Strain of the diameter of each artery over a beat.
STRAIN: dict[str, float] = {
    "aorta": 0.062, **{n: math.sqrt(1.0 + mean) - 1.0 for n, (mean, _) in _AREA.items()}
}  # fmt: skip


@lru_cache
def _cut_log_normal(mean: float, sd: float) -> tuple[float, float]:
    """The median and the spread of the logarithm of the log-normal that has ``mean`` and ``sd`` after its cut at
    ``_MOST``: its k-th moment is ``median^k exp(k^2 s^2 / 2) below(_MOST - k s) / below(_MOST)``."""
    below = lambda z: 0.5 * math.erfc(-z / math.sqrt(2.0))  # noqa: E731
    part = lambda k, s: math.exp(k * k * s * s / 2) * below(_MOST - k * s) / below(_MOST)  # noqa: E731
    low, high = 0.0, 1.2
    for _ in range(60):
        s = 0.5 * (low + high)
        if part(2, s) / part(1, s) ** 2 < 1.0 + (sd / mean) ** 2:
            low = s
        else:
            high = s
    return mean / part(1, s), s


@dataclass(frozen=True)
class Walls:
    """Walls that move: ``strain`` replaces entries of :data:`STRAIN`, by the name of a vessel or net. ``seed``
    draws the others for one patient; both sides of the brain get the same."""

    strain: Mapping[str, float] = field(default_factory=dict)
    seed: int | None = None

    def __post_init__(self) -> None:
        if bad := {n: e for n, e in self.strain.items() if not 0 <= e <= 0.3}:
            raise ValueError(f"Walls: a strain must be in [0, 0.3], got {bad}")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise ValueError(f"Walls: seed must be a whole number or None, got {self.seed!r}")

    def strains(self) -> dict[str, float]:
        """The strain of every artery that has one."""
        if self.seed is None:
            return {**STRAIN, **self.strain}
        from spectramr_io import _native

        def draw(what: str) -> np.random.Generator:
            return np.random.default_rng(_native.derive_seed(self.seed, "vessel_wall", [what]))

        drawn = {"aorta": float(draw("aorta").uniform(*_AORTA))}
        for name, (mean, sd) in _AREA.items():
            gen, z = draw(name.removesuffix("_left").removesuffix("_right")), math.inf
            while z > _MOST:
                z = float(gen.standard_normal())
            median, wide = _cut_log_normal(mean, sd)
            drawn[name] = math.sqrt(1.0 + median * math.exp(wide * z)) - 1.0
        return {**drawn, **self.strain}


@dataclass(frozen=True, eq=False)
class Wall:
    """What moving walls change in the ``n`` cells of a ``VolumeFlow``.

    ``strain`` ``(vessel,)`` is that of the diameter; ``area`` ``(vessel, frame)`` is that of a lumen over the drawn one in a regular beat and ``rate`` its slope in
    1/s; ``beats`` holds both ``(2, vessel, beat, frame)`` for the beats of an irregular ``heartbeat``.
    ``kind`` ``(n,)`` says what a cell is, ``gain`` is the profile of a lumen cell at diastole and ``stored``
    what 1/s of growth adds to the speed on its axis, cm/s. A cell of a ring fills while the growth of
    its vessel runs from ``before`` over ``room``. ``taken`` is the flow of the blood in the rings; its maps
    are those of the cells ``source``."""

    strain: np.ndarray
    area: np.ndarray
    rate: np.ndarray
    plug: bool
    kind: Any
    gain: Any
    stored: Any
    before: Any
    room: Any
    heartbeat: Any
    beats: np.ndarray | None = None
    taken: Any = None
    source: Any = None
    # The speeds of the last waveforms: every phase and encoding of a cine asks for them.
    _last: list = field(default_factory=list, init=False, repr=False)

    def for_rows(self, of: np.ndarray) -> Wall:
        """These walls for a flow whose waveforms are of the vessels ``of``."""
        beats = None if self.beats is None else self.beats[:, of]
        curves = {"strain": self.strain[of], "area": self.area[of], "rate": self.rate[of]}
        return replace(self, **curves, beats=beats)

    def only(self, own: Any) -> Wall:
        rows = {n: getattr(self, n)[own] for n in ("kind", "gain", "stored", "before", "room")}
        return replace(self, **rows, source=None if self.source is None else self.source[own])

    def many(self, count: int) -> Wall:
        """These walls ``count`` times, for ``VolumeFlow.many``."""
        rows = {
            n: getattr(self, n).repeat(count) for n in ("kind", "gain", "stored", "before", "room")
        }
        return replace(self, **rows)

    def _at(self, rows: np.ndarray, vessel: Any, frame: int | slice | list | None) -> Any:
        """``(n,)``, or ``(frame, n)`` of a slice or a list."""
        import torch

        row = rows.mean(1) if frame is None else rows[:, frame].T
        return torch.tensor(row, device=vessel.device)[..., vessel]

    def _curve(self, which: int, vessel: Any, frame: Any) -> Any:
        """:meth:`_at` of the area (0) or its slope (1), of an ``Instant`` that of its own beat."""
        if self.beats is None or frame is None:
            return self._at((self.area, self.rate)[which], vessel, frame)
        beat = frame.beat + self.heartbeat.before
        if isinstance(beat, np.ndarray):  # (state, vessel)
            return self._at(self.beats[which][:, beat, frame.frame].T.reshape(-1, 1), vessel, 0)
        return self._at(self.beats[which, :, beat], vessel, frame.frame)

    def share(self, vessel: Any, frame: Any) -> Any:
        """``(n,)``, or ``(frame, n)`` of a list: how much of its signal at rest each cell has at ``frame``."""
        import torch

        blood = (self._curve(0, vessel, frame) - 1.0 - self.before) / self.room
        blood = blood.clamp(0.0, 1.0)
        out = torch.where(self.kind == TAKEN, blood, 1.0 - blood)
        return torch.where(self.kind == LUMEN, 1.0, out)

    def stretch(self, vessel: Any, frame: Any) -> Any:
        """``(n,)`` the speed of each cell over that with the drawn lumen."""
        import torch

        area = self._curve(0, vessel, frame)
        if self.plug:
            return 1.0 / area
        inner = (1.0 / area + (1.0 - 1.0 / area) / self.gain) / area
        # The blood of a ring lies between the drawn wall and the wall of the moment.
        middle = (1.0 + area.sqrt()).square() / 4.0
        return torch.where(self.kind == TAKEN, (1.0 - middle / area) / area, inner)

    def _speeds(self, vessel: Any, waves_cm_s: np.ndarray, frame: slice | None) -> Any:
        grown = self._curve(1, vessel, frame) * self.stored
        axis = self._at(
            waves_cm_s, vessel, frame if self.beats is None or frame is None else frame.frame
        )
        return self.stretch(vessel, frame) * (axis + grown)

    def _beat(self, vessel: Any, waves_cm_s: np.ndarray) -> tuple[Any, Any]:
        """The speeds ``(frame, n)`` of a beat and the least and the most of each cell ``(2, n)``."""
        import torch

        if not self._last or not np.array_equal(self._last[0], waves_cm_s):
            rows = self._speeds(vessel, waves_cm_s, slice(None))
            self._last[:] = waves_cm_s, (rows, torch.stack([rows.amin(0), rows.amax(0)]))
        return self._last[1]

    def speed_cm_s(self, vessel: Any, waves_cm_s: np.ndarray, frame: Any) -> Any:
        """``(n,)`` what multiplies ``VolumeFlow.unit`` at ``frame``, for the waveforms ``waves_cm_s``."""
        if frame is None:
            return self._speeds(vessel, waves_cm_s, None)
        if self.beats is not None and isinstance(frame.beat, np.ndarray):
            axis = (waves_cm_s[:, frame.frame] * frame.pace).T.reshape(-1, 1)
            axis = self._at(axis, vessel, 0) + self._curve(1, vessel, frame) * self.stored
            return self.stretch(vessel, frame) * axis
        if self.beats is not None:
            return self._speeds(vessel, waves_cm_s * frame.pace, frame)
        return self._beat(vessel, waves_cm_s)[0][frame]

    def reach_cm_s(self, vessel: Any, waves_cm_s: np.ndarray) -> Any:
        """``(2, n)`` the least and the most of :meth:`speed_cm_s` in any frame of a regular beat."""
        return self._beat(vessel, waves_cm_s)[1]

    def history(self, flow: Any, frame: Any) -> Any:
        """``flow`` with fixed walls whose blood has seen the same pulses as with these at ``frame``: its ways are
        those of blood that keeps its share of the radius, and a ``wall_history.Drift`` says how it went them."""
        import torch

        gain = self.stretch(flow.vessel, frame) * self._curve(0, flow.vessel, frame)
        ways = {
            name: torch.where(gain > 1e-9, way / gain.clamp_min(1e-9), math.inf)
            for name in ("travel_mm", "onward_mm") if (way := getattr(flow, name)) is not None
        }  # fmt: skip
        if frame is None or flow.heartbeat is None:  # the mean over the beat, which stores nothing
            return flow._but(wall=None, waves_cm_s=flow.waves_cm_s / self.area, **ways)
        sigma = torch.ones_like(gain) if self.plug else (2.0 * self.gain * gain).clamp(0.0, 2.0)
        return flow._but(wall=None, _drift=Drift(self, sigma, self.stored), **ways)

    def area_back(self, frame: Any, back_s: np.ndarray) -> np.ndarray:
        """``(vessel, time)``: the area of each lumen ``back_s`` before ``frame``."""
        frames, h = self.area.shape[1], self.heartbeat
        if self.beats is None:
            share, stroke = (frame + 0.5) / frames - back_s / (h.rr_ms * 1e-3), 1.0
        else:
            clock = BeatClock(h, frames, frame.beat, frame.frame, back_s[-1])
            share, stroke = clock.beats(back_s)
        # An axis of states in front goes with the vessels.
        wide = stroke * distension(share)[0]
        area = (1.0 + self.strain[:, None] * wide[..., None, :]) ** 2
        return area.reshape(-1, len(back_s))


def _areas(
    strain: np.ndarray, frames: int, stroke: Any, per_s: Any
) -> tuple[np.ndarray, np.ndarray]:
    """``(vessel, ..., frame)``: the area of each lumen over the drawn one and its slope in 1/s, in beats of
    ``stroke`` that pass ``per_s`` shares of a regular beat in a second."""
    h, slope = distension((np.arange(frames) + 0.5) / frames)
    more = strain.reshape(-1, *[1] * max(1, np.ndim(stroke))) * stroke
    wide = 1.0 + more * h
    return wide**2, 2.0 * wide * more * slope * per_s


def filled(layers: Sequence[Any], flow: Any) -> list[Any]:
    """``layers`` with the cells of the rings of ``flow`` full of the blood beside them."""
    import torch

    taken, rows = flow.wall.taken, {}
    for name in _MAPS:
        flat = torch.stack([getattr(m, name) for m in layers]).flatten()
        flat[taken.cells] = flat[taken.wall.source]
        rows[name] = flat.view(flow.shape)
    return [replace(m, **{n: v[i] for n, v in rows.items()}) for i, m in enumerate(layers)]


def _beside(owner: Any, free: Any) -> tuple[Any, Any]:
    """The cells of ``free`` that touch a cell with an ``owner`` across a face, and that owner."""
    import torch

    found = torch.full_like(owner, -1)
    for axis in range(3):
        size = owner.shape[axis] - 1
        for a, b in ((0, 1), (1, 0)):
            to, of = found.narrow(axis, b, size), owner.narrow(axis, a, size)
            to.copy_(torch.where(to < 0, of, to))
    found = torch.where(free, found, -1).flatten()
    cells = (found >= 0).nonzero()[:, 0]
    return cells, found[cells]


def _numbered(tubes: Sequence[Any], vessel: Any) -> tuple[Any, int]:
    """The part of a net, or the vessel, that each cell belongs to, and how many there are. Blood at rest
    beside a jet, which comes after the cells of ``tubes``, counts with the first cell of its vessel."""
    import torch

    rows, first = [], 0
    for tube in tubes:
        rows.append(first + (torch.zeros_like(tube.cells) if tube.part is None else tube.part))
        first += 1 if tube.part is None or not len(tube.part) else int(tube.part.max()) + 1
    part = torch.cat(rows)
    of = torch.searchsorted(vessel[: len(part)].contiguous(), vessel[len(part) :].contiguous())
    return torch.cat([part, part[of]]), first


def _rings(flow: Any, part: Any, count: int, growth: Any, blood: Any) -> tuple[Any, ...]:
    """``(cells, neighbour in the lumen, before, room)`` of the rings that hold the most ``growth`` ``(vessel,)`` of
    the volume of each part, and which parts found no room."""
    import torch

    device = flow.cells.device
    owner = torch.full((math.prod(flow.shape),), -1, dtype=torch.int64, device=device)
    moves = growth[flow.vessel] > 0
    owner[flow.cells[moves]] = torch.arange(len(flow.cells), device=device)[moves]
    owner = owner.view(flow.shape)
    while len((found := _beside(owner, blood & (owner < 0)))[0]):
        owner.view(-1)[found[0]] = found[1]  # blood at rest beside a jet is lumen too
    many = lambda of: torch.bincount(part[of], minlength=count).double()  # noqa: E731
    lumen = many(owner[owner >= 0])
    need = torch.zeros(count, dtype=torch.float64, device=device)
    need[part] = growth[flow.vessel]
    need[lumen == 0] = 0.0
    held, rows = torch.zeros_like(need), []
    for _ in range(_RINGS):
        cells, of = _beside(owner, ~blood & (owner < 0))
        some = (held < need)[part[of]]
        cells, of = cells[some], of[some]
        if not len(cells):
            break
        room = many(of) / lumen.clamp_min(1.0)
        rows.append((cells, of, held[part[of]], room[part[of]]))
        held = held + room
        owner.view(-1)[cells] = of
    if not rows:
        return cells, of, held[:0], held[:0], held < need
    return *(torch.cat(v) for v in zip(*rows, strict=True)), held < need


def with_walls(
    flow: Any, tubes: Sequence[Any], names: Sequence[str], blood: Any, walls: Walls, plug: bool
) -> Any:
    """``flow`` of ``tubes``, one for each vessel of ``names``, with moving walls. ``blood`` ``(layer, h, w)`` are
    the cells of the maps that hold blood."""
    import torch

    if not isinstance(walls, Walls):
        raise TypeError(f"vessel_flow: walls must be a Walls, got {type(walls).__name__}")
    if unknown := sorted(set(walls.strain) - set(names)):
        raise ValueError(f"vessel_flow: walls of {unknown}; there are {sorted(names)}")
    if (heartbeat := flow.heartbeat) is None:
        raise ValueError("vessel_flow: moving walls need a heartbeat")
    strains = walls.strains()
    strain = np.array([strains.get(n, 0.0) for n in names])
    if not strain.any():
        raise ValueError(f"vessel_flow: none of {sorted(names)} has a wall that moves")
    area, rate = _areas(strain, flow.frames, 1.0, 1e3 / heartbeat.rr_ms)
    beats, widest = None, area.max(1)
    if not heartbeat.regular:
        b, early = _beats(heartbeat), (np.arange(flow.frames) + 0.5) / flow.frames < END_SYSTOLE
        faster = np.where(
            early, END_SYSTOLE / b["systole"][:, None],
            (1.0 - END_SYSTOLE) / (b["rr"] - b["systole"])[:, None],
        )  # fmt: skip
        beats = np.stack(_areas(strain, flow.frames, b["stroke"][:, None], faster))
        widest = np.maximum(widest, beats[0].max((1, 2)))

    device, n = flow.cells.device, len(flow.cells)
    part, count = _numbered(tubes, flow.vessel)
    growth = torch.tensor(widest - 1.0, device=device)
    cells, of, before, room, short = _rings(flow, part, count, growth, blood)
    if bool(short.any()):
        own = torch.unique(flow.vessel[short[part]]).tolist()
        raise ValueError(f"vessel_flow: no room for the walls of {[names[i] for i in own]}")
    fill = torch.ones(n - sum(len(t.cells) for t in tubes), dtype=torch.float64, device=device)
    gain = torch.cat([*(t.gain.double() for t in tubes), fill])
    stored = torch.cat([*(t.stored.double() for t in tubes), 0 * fill])
    m = len(cells)
    code = lambda k, i: torch.full((i,), k, dtype=torch.int64, device=device)  # noqa: E731
    join = lambda a, b: torch.cat([a, b.to(a.dtype)], -1)  # noqa: E731
    ones, rest = torch.ones_like(before), torch.full((2, m), math.inf, device=device).double()
    curves = {
        "strain": strain, "area": area, "rate": rate, "plug": plug, "heartbeat": heartbeat, "beats": beats
    }  # fmt: skip
    ways = {
        name: way[:, of] * gain[of] for name in ("travel_mm", "onward_mm")
        if (way := getattr(flow, name)) is not None
    }  # fmt: skip
    taken = replace(
        flow, cells=cells, unit=(flow.unit[:, of] / gain[of]).float(), vessel=flow.vessel[of], **ways,
        spread=None if flow.spread is None else flow.spread[of],
        wall=Wall(
            **curves, kind=code(TAKEN, m), gain=ones, stored=stored[of], before=before, room=room,
            source=flow.cells[of],
        ),
    )  # fmt: skip
    moving = [(k, e, a) for k, e, a in zip(names, strain, area, strict=True) if e]
    flow.record["walls"] = {
        "strain": {k: float(e) for k, e, _ in moving}, "area": {k: a.tolist() for k, _, a in moving}
    }  # fmt: skip
    return replace(
        flow, cells=join(flow.cells, cells), unit=join(flow.unit, 0 * taken.unit),
        vessel=join(flow.vessel, taken.vessel), travel_mm=join(flow.travel_mm, rest),
        onward_mm=None if flow.onward_mm is None else join(flow.onward_mm, rest),
        spread=None if flow.spread is None else join(flow.spread, 0 * taken.spread),
        wall=Wall(
            **curves, kind=join(code(LUMEN, n), code(TISSUE, m)), gain=join(gain, ones),
            stored=join(stored, 0 * ones), before=join(0 * gain, before),
            room=join(torch.ones_like(gain), room), taken=taken,
        ),
    )  # fmt: skip
