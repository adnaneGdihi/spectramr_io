"""How two anatomies of a body are stretched until they meet at a joint. SIMULATED.

At a joint both anatomies are measured: the outline of the skin, and from front to back the middle of the airway, of the aorta and of the spinal
canal, where both have them. Near it each side is stretched in the plane until these agree, so that no skin, windpipe, aorta or cord steps. From front to back the
stretch is linear between two such places; from right to left it is that of the skin in each of the :data:`BAND_MM` bands of y. It fades with
the distance from the joint.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

from spectramr_io.patient_twin import launch

__all__ = ["BAND_MM", "MARKS", "Joint", "Outline", "Warp", "joint", "measure", "sampled"]

#: The grid on which an outline is measured: cells and mm.
CELLS, FOV = 240, 480.0
#: What may be measured between the front and the back of the skin: its label, and from where to where along x it is looked for, mm.
MARKS = {
    "airway": ("gas", -25.0, 25.0),
    "aorta": ("blood", 0.0, 25.0),
    "canal": ("csf", -25.0, 25.0),
}
#: The least number of cells of a mark, and the least distance of two places from front to back in mm.
_FEW, _APART = 5, 4.0
#: The height of a band in mm; one that holds less than this share of the width of the body takes the stretch of the widest.
BAND_MM, _NARROW = 10.0, 0.3


@dataclass(frozen=True, eq=False)
class Outline:
    """The rows ``y`` of a slice that meet the skin, its ends ``left`` and ``right`` in each, and the ``y`` of the :data:`MARKS` that were found, mm."""

    y: np.ndarray
    low: np.ndarray
    high: np.ndarray
    marks: Mapping[str, float]

    @property
    def ends(self) -> tuple[float, float]:
        """The skin in front and behind."""
        half = FOV / CELLS / 2
        return float(self.y[0] - half), float(self.y[-1] + half)


def measure(labels: Any, code: Callable[[str], int]) -> Outline:
    """The outline of one slice of ``labels`` ``(CELLS, CELLS)`` about the origin; ``code`` gives the number of a label."""
    held = np.asarray(labels.cpu())
    step = FOV / CELLS
    at = (np.arange(CELLS) + 0.5) * step - FOV / 2
    body = held != 0
    rows = np.flatnonzero(body.any(1))
    marks = {}
    for name, (label, right, left) in MARKS.items():
        own = np.nonzero((held == code(label)) & ((at > right) & (at < left))[None])[0]
        if len(own) >= _FEW:
            marks[name] = float(np.median(at[own]))
    return Outline(
        at[rows], at[body[rows].argmax(1)] - step / 2, at[CELLS - 1 - body[rows, ::-1].argmax(1)] + step / 2, marks
    )  # fmt: skip


@dataclass(frozen=True, eq=False)
class Warp:
    """The stretch of one anatomy at one height. The bands between the places ``body`` along y have their edges at ``own`` in the anatomy, and
    band ``i`` maps ``x`` to ``x_scale[i] x + x_shift[i]``. The first and the last band go on without an end."""

    body: np.ndarray
    own: np.ndarray
    x_scale: np.ndarray
    x_shift: np.ndarray

    def band(self, y: Any) -> Any:
        """The band in which ``y`` of the body lies."""
        return np.searchsorted(self.body[1:-1], y, side="right")

    def affine(self, i: int) -> tuple[float, float, float, float]:
        """``(sx, tx, sy, ty)`` of band ``i``: the point ``p`` of the body is ``s p + t`` in the anatomy."""
        (a, b), (p, q) = self.body[i : i + 2], self.own[i : i + 2]
        sy = float((q - p) / (b - a))
        return float(self.x_scale[i]), float(self.x_shift[i]), sy, float(p - sy * a)

    def to_body(self, x: float, y: float) -> tuple[float, float]:
        """Where the point ``(x, y)`` of the anatomy lies in the body."""
        sx, tx, sy, ty = self.affine(int(np.searchsorted(self.own[1:-1], y, side="right")))
        return (x - tx) / sx, (y - ty) / sy


@dataclass(frozen=True, eq=False)
class Joint:
    """Two anatomies at the height ``z``, ``taper`` mm from which they are as drawn. The ``bands`` have their edges at one place in the body and at
    another in each anatomy; ``x`` holds the scale and the shift in each band. The lower anatomy comes first."""

    z: float
    taper: float
    names: tuple[str, ...]
    bands: np.ndarray
    own: tuple[np.ndarray, np.ndarray]
    x: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]

    def warp(self, side: int, z: float) -> Warp | None:
        """The stretch of the lower (0) or the upper (1) anatomy at the height ``z``, None where there is none; beyond the joint it is that of the joint."""
        away = (self.z - z) if side == 0 else (z - self.z)
        near = 1.0 - max(away, 0.0) / self.taper
        if near <= 0:
            return None
        w = near * near * (3 - 2 * near)  # smooth at both ends
        scale, shift = self.x[side]
        return Warp(
            self.bands,
            self.bands + w * (self.own[side] - self.bands),
            1.0 + w * (scale - 1.0),
            w * shift,
        )

    def record(self) -> dict[str, Any]:
        return {"z_mm": self.z, "taper_mm": self.taper, "meet": ["skin", *self.names]}


def joint(
    z: float, taper: float, below: float, marks: Sequence[str], lower: Outline, upper: Outline, back: tuple[float, float]
) -> Joint:  # fmt: skip
    """The joint at ``z`` whose shared outline is ``below`` parts that of the ``lower`` anatomy. ``marks`` are named from front to back; one that a side
    lacks, or that lies too close to another place, is left out. ``back`` is how far behind its own frame each anatomy lies in the body; the warps
    leave that shift in."""
    both = (lower, upper)

    def mixed(a: Any, b: Any) -> Any:
        return below * a + (1 - below) * b

    names: list[str] = []
    for name in marks:
        if name not in lower.marks or name not in upper.marks:
            continue
        before = [o.marks[names[-1]] if names else o.ends[0] for o in both]
        room = [
            min(o.marks[name] - a, o.ends[1] - o.marks[name])
            for o, a in zip(both, before, strict=True)
        ]
        if min(room) >= _APART:
            names.append(name)
    places = [
        np.array([o.ends[0], *(o.marks[n] for n in names), o.ends[1]]) + d
        for o, d in zip(both, back, strict=True)
    ]
    shared = mixed(*places)
    bands = np.concatenate([
        np.linspace(a, b, max(1, round((b - a) / BAND_MM)) + 1)[:-1] for a, b in pairwise(shared)
    ] + [shared[-1:]])  # fmt: skip
    own = tuple(np.interp(bands, shared, p) for p in places)
    # The skin at both sides in the middle of each band.
    ends = [
        [np.interp((e[1:] + e[:-1]) / 2 - d, o.y, v) for v in (o.low, o.high)]
        for o, e, d in zip(both, own, back, strict=True)
    ]
    low, high = (mixed(*(e[i] for e in ends)) for i in (0, 1))
    x = []
    for a, b in ends:
        scale = (b - a) / (high - low)
        shift = a - scale * low
        wide = (high - low) >= _NARROW * (high - low).max()
        near = np.abs(np.flatnonzero(wide)[None] - np.arange(len(low))[:, None]).argmin(1)
        near = np.flatnonzero(wide)[near]
        x.append((scale[near], shift[near]))
    return Joint(z, taper, tuple(names), bands, own, (x[0], x[1]))


def sampled(
    scenes: list[dict], warps: Sequence[Warp | None], backs: Sequence[float], line: tuple, dev: Any
) -> tuple[Any, Any]:
    """``launch`` of ``line``, ``(cells, step, origin)`` in the body, through every scene. Scenes that a joint stretches are sampled in bands."""
    import torch

    (rows, cols), (dy, dx), (oy, ox) = line
    at = oy + (np.arange(rows) + 0.5) * dy
    # Pieces of equal height go in one launch: the scene, its first row and its affine map.
    groups: dict[int, list[tuple[int, int, tuple[float, float, float, float]]]] = {}
    for n, warp in enumerate(warps):
        if warp is None:
            groups.setdefault(rows, []).append((n, 0, (1.0, 0.0, 1.0, 0.0)))
            continue
        band = warp.band(at)
        first = np.flatnonzero(np.diff(band, prepend=-1))
        for r0, r1 in zip(first, [*first[1:], rows], strict=True):
            groups.setdefault(int(r1 - r0), []).append((n, int(r0), warp.affine(int(band[r0]))))
    maps = torch.empty((len(scenes), rows, 6, cols), dtype=torch.float32, device=dev)
    labels = torch.empty((len(scenes), rows, cols), dtype=torch.uint8, device=dev)
    for height, held in groups.items():
        jobs = [
            {
                **scenes[n], "cells": (height, cols), "step": (dy * sy, dx * sx),
                "origin": ((oy + r0 * dy) * sy + ty - backs[n], ox * sx + tx),
            }
            for n, r0, (sx, tx, sy, ty) in held
        ]  # fmt: skip
        m, a = launch(jobs, dev)
        if len(jobs) == len(scenes) and height == rows:
            return m, a
        which = torch.tensor([[n] for n, _, _ in held], device=dev)
        at_rows = torch.tensor([[r0] for _, r0, _ in held], device=dev) + torch.arange(
            height, device=dev
        )
        maps[which, at_rows], labels[which, at_rows] = m.movedim(1, 2), a
    return maps.movedim(2, 1), labels
