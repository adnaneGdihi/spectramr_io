"""Blood of the two ventricles through a short-axis slice, from their volume alone. SIMULATED.

The apex of a ventricle is closed and blood keeps its volume. So the plane of blood that has a given volume below
it keeps that volume, whatever the wall does: it goes down as the ventricle fills and up as it empties. What is
more than the ventricle holds has left it, and blood at equilibrium comes in its place. ASSUMPTIONS: one speed over
each section (no jet, no vortex, no mixing); the base is towards the head, +z; papillary muscle moves as blood does.

Muscle keeps its volume too (:func:`muscle`): its section grows by what the ventricle shortens. ASSUMPTIONS: the apex
is at rest, every height over it shrinks as the ventricle does, and the wall goes on above the base."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from spectramr_io import _native

__all__ = ["Chamber", "Track", "chambers", "muscle"]

#: Heights and contractions of the table of volumes, and rays around the ventricle.
_HEIGHTS, _BEATS, _RAYS = 513, 33, 96
#: Heights over half of the right ventricle at which its volume is counted.
_HALF = 32


class Track(NamedTuple):
    """Equal volumes of blood of one ventricle: the ``heights`` ``(level, edge)`` in mm of their edges at the contractions
    of the table, the volume below the ``first`` and that of ``one``, and what the ventricle holds at each pulse, ml."""

    heights: Any
    first: float
    one: float
    held: Any


class Chamber:
    """The volume ``below`` ``(contraction, height)`` in ml each height ``z``, mm from the centre."""

    def __init__(self, z: Any, contraction: Any, area_mm2: Any) -> None:
        self.z, self.contraction = np.asarray(z), np.asarray(contraction)
        steps = 0.5 * (area_mm2[:, 1:] + area_mm2[:, :-1]) * np.diff(self.z) * 1e-3
        self.below = np.concatenate([np.zeros((len(steps), 1)), np.cumsum(steps, 1)], 1)

    def level(self, beat: Any) -> Any:
        """The place of each contraction among those of the table."""
        return np.interp(beat, self.contraction, np.arange(len(self.contraction)))

    def total(self, beat: Any) -> Any:
        """The volume at each contraction, ml."""
        return np.interp(beat, self.contraction, self.below[:, -1])

    def track(
        self, beat: Any, lift_mm: Any, slab_mm: tuple[float, float], many: int
    ) -> Track | None:
        """The blood that is in the slab at one of the pulses, of contraction ``beat`` with the centre ``lift_mm``
        above that of the slice; ``many`` parcels fill it where it holds most. None: it never has blood."""
        lift, back = np.unique(np.round(lift_mm, 2), return_inverse=True)
        on = self.level(beat)
        low = np.minimum(on.astype(int), len(self.contraction) - 2)
        ends = []
        for edge in slab_mm:
            table = np.stack([np.interp(edge - lift, self.z, row) for row in self.below])
            ends.append(table[low, back] * (1 - on + low) + table[low + 1, back] * (on - low))
        most = float((ends[1] - ends[0]).max())
        if most <= 0:
            return None
        first, last = float(ends[0].min()), float(ends[1].max())
        n = math.ceil(many * (last - first) / most)
        volume = np.linspace(first, last, n + 1)
        heights = np.stack([np.interp(volume, *self._rising(row)) for row in self.below])
        return Track(heights, first, (last - first) / n, self.total(beat))

    def _rising(self, below: Any) -> tuple[Any, Any]:
        """The volumes and heights where ``below`` grows, for its inverse."""
        first = max(int(np.argmax(below > 0)) - 1, 0)
        last = int(np.argmax(below >= below[-1])) + 1
        return below[first:last], self.z[first:last]


def _beats(strongest: float) -> Any:
    """The contractions of a table."""
    return np.linspace(0.0, max(1.0, strongest), _BEATS)


def _between(rest: Any, full: Any, beat: Any) -> Any:
    rest, full = np.asarray(rest, float), np.asarray(full, float)
    return rest + (full - rest) * beat


def _length(rest: Any, full: Any, beat: Any) -> Any:
    """The length of a ventricle at a contraction, from those at 0 and at 1: one over it is linear."""
    return 1 / _between(1 / np.asarray(rest, float), 1 / np.asarray(full, float), beat)


def _heart_at(rest: Mapping, full: Mapping, beat: float) -> dict[str, Any]:
    """The ventricle's record at a contraction, from those at 0 and at 1: radii and sections are linear in it."""
    a, b = rest["now"], full["now"]
    now = {n: _between(a[n], b[n], beat).tolist() for n in ("inner_mm", "section_mm2")}
    length = _length(a["half_lengths_mm"], b["half_lengths_mm"], beat)
    return {**full, "now": now | {"half_lengths_mm": length.tolist()}}


def chambers(rest: Any, full: Any, strongest: float) -> dict[str, Chamber]:
    """``{"left", "right"}`` of a heart from its maps at end-diastole and end-systole, for contractions up to
    ``strongest``."""
    import torch

    from spectramr_io.heart_function import wall_radii

    heart, end = rest.record["heart"], full.record["heart"]
    beats = _beats(strongest)
    angle = (torch.arange(_RAYS, dtype=torch.float64) + 0.5) * 2 * math.pi / _RAYS
    right = heart["right"]
    high = 1.01 * max(float(v) for v in (*heart["now"]["half_lengths_mm"], right["rest_mm"][2]))
    z = torch.linspace(-high, high, _HEIGHTS, dtype=torch.float64)
    states = [_heart_at(heart, end, beat) for beat in beats.tolist()]
    radii = [wall_radii(h, "now", angle[:, None], z[None]) for h in states]
    left = Chamber(z, beats, torch.stack([(v**2).mean(0) * math.pi for v, _ in radii]).numpy())
    # The right ventricle ejects what the left one does and shortens as it does (``patient/right.rs``).
    held = left.below[:, -1]
    want = np.maximum(right["end_diastolic_ml"] - (held[0] - held), right["least_ml"])
    lengths = np.asarray([h["now"]["half_lengths_mm"][0] for h in states])
    long = right["rest_mm"][2] * lengths / lengths[0]
    # Its radii are solved where the renderer's are, from the wall of the left one at some heights of its own.
    share = (torch.arange(_HALF, dtype=torch.float64) + 0.5) / _HALF
    area = [
        _native.patient_right_sections(
            one, held, _HALF, z.numpy(),
            wall_radii(h, "now", angle[None], torch.cat([share * one, z])[:, None])[1].flatten().numpy(),
        )
        for h, one, held in zip(states, long.tolist(), want.tolist(), strict=True)
    ]  # fmt: skip
    return {"left": left, "right": Chamber(z, beats, np.stack(area))}


def muscle(rest: Any, full: Any, strongest: float) -> Chamber:
    """The wall of the ventricles of the same maps, as a chamber that nothing enters or leaves. The renderer shortens
    the ventricle about its centre and draws no motion through the middle slice; that shape stays as it is."""
    beats = _beats(strongest)
    (length, long), (end, _) = (m.record["heart"]["now"]["half_lengths_mm"] for m in (rest, full))
    grown = length / _length(length, end, beats)
    # Long enough that no layer which the slice can see is above the end.
    z = np.linspace(-long, 2 * long, _HEIGHTS)
    # Any section at rest gives the same heights: of 100 mm2, 10 mm hold 1 ml.
    return Chamber(z, beats, np.repeat(100.0 * grown[:, None], _HEIGHTS, 1))
