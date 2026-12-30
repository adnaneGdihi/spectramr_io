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

from spectramr_io import dispatch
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
#: The distance of two places of :meth:`Joint.carried`, mm.
_FINE_MM = 10.0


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
    low = at[body[rows].argmax(1)] - step / 2
    high = at[CELLS - 1 - body[rows, ::-1].argmax(1)] + step / 2
    return Outline(at[rows], _even(low), _even(high), marks)


def _even(edge: np.ndarray) -> np.ndarray:
    """``edge`` without the grain of the cells: the mean of five rows."""
    out = edge.copy()
    out[2:-2] = np.convolve(edge, np.ones(5) / 5, "valid")
    return out


@dataclass(frozen=True, eq=False)
class Warp:
    """The stretch of one anatomy at one height. The places ``body`` along y lie at ``own`` in the anatomy, where ``x`` goes to ``x_scale x + x_shift``;
    all of them go on in straight lines between two places. Before the first and behind the last, y goes on and x stays."""

    body: np.ndarray
    own: np.ndarray
    x_scale: np.ndarray
    x_shift: np.ndarray

    def band(self, y: Any) -> Any:
        """The place before ``y`` of the body, -1 in front of them all."""
        return np.searchsorted(self.body, y, side="right") - 1

    def across(self, y: Any) -> np.ndarray:
        """The scale and the shift of x at ``y`` of the body."""
        return np.array([np.interp(y, self.body, v) for v in (self.x_scale, self.x_shift)])

    def along(self, i: int) -> tuple[float, float]:
        """The scale and the shift of y in band ``i``."""
        i = min(max(i, 0), len(self.body) - 2)
        (a, b), (p, q) = self.body[i : i + 2], self.own[i : i + 2]
        scale = float((q - p) / (b - a))
        return scale, float(p - scale * a)

    def to_body(self, x: float, y: float) -> tuple[float, float]:
        """Where the point ``(x, y)`` of the anatomy lies in the body."""
        scale, shift = self.along(int(np.searchsorted(self.own, y, side="right")) - 1)
        at = (y - shift) / scale
        sx, tx = self.across(at)
        return float((x - tx) / sx), at


@dataclass(frozen=True, eq=False)
class Joint:
    """Two anatomies at the height ``z``, ``taper`` mm from which they are as drawn. The ``bands`` have their edges at one place in the body and at
    another in each anatomy; ``x`` holds the scale and the shift at each edge. The lower anatomy comes first."""

    z: float
    taper: float
    names: tuple[str, ...]
    bands: np.ndarray
    own: tuple[np.ndarray, np.ndarray]
    x: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    #: The part of the shared outline that the lower anatomy gives.
    below: float = 0.5

    def warp(self, side: int, z: float) -> Warp | None:
        """The stretch of the lower (0) or the upper (1) anatomy at the height ``z``, None where there is none; beyond the joint it is that of the joint."""
        away = (self.z - z) if side == 0 else (z - self.z)
        near = 1.0 - max(away, 0.0) / self.taper
        if near <= 0:
            return None
        if side == 0 and self.below == 1.0:
            return None  # the shared outline is its own
        w = near * near * (3 - 2 * near)  # smooth at both ends
        scale, shift = self.x[side]
        return Warp(
            self.bands,
            self.bands + w * (self.own[side] - self.bands),
            1.0 + w * (scale - 1.0),
            w * shift,
        )

    def carried(self, z: float) -> Warp:
        """The stretch at the height ``z`` above the joint of what the lower anatomy has there, if it goes with the upper one: a place that the upper
        one puts at ``z`` where it has another at the joint."""
        here, joint = self.warp(1, z), self.warp(1, self.z)
        assert joint is not None
        long = self.bands[-1] - self.bands[0]
        body = np.linspace(self.bands[0], self.bands[-1], round(long / _FINE_MM) + 1)
        there = body if here is None else np.interp(body, here.body, here.own)
        own = np.interp(there, joint.own, joint.body)
        scale, shift = (1.0, 0.0) if here is None else here.across(body)
        by, on = joint.across(own)
        return Warp(body, own, scale / by, (shift - on) / by)

    def record(self) -> dict[str, Any]:
        return {"z_mm": self.z, "taper_mm": self.taper, "meet": ["skin", *self.names]}


def _bridged(at: np.ndarray, high: np.ndarray) -> np.ndarray:
    """``high`` without hollows: skin spans the notch where jaw and skull meet."""
    on: list[int] = []
    for i in range(len(at)):
        while len(on) > 1 and (high[on[-1]] - high[on[-2]]) * (at[i] - at[on[-2]]) <= (
            high[i] - high[on[-2]]
        ) * (at[on[-1]] - at[on[-2]]):
            on.pop()
        on.append(i)
    return np.interp(at, at[on], high[on])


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
    # The skin at both sides at each place.
    ends = [
        [np.interp(e - d, o.y, v) for v in (o.low, o.high)]
        for o, e, d in zip(both, own, back, strict=True)
    ]
    low, high = (mixed(*(e[i] for e in ends)) for i in (0, 1))
    if below != 1.0:
        low, high = -_bridged(bands, -low), _bridged(bands, high)
    x = []
    for a, b in ends:
        scale = (b - a) / (high - low)
        shift = a - scale * low
        wide = (high - low) >= _NARROW * (high - low).max()
        near = np.abs(np.flatnonzero(wide)[None] - np.arange(len(low))[:, None]).argmin(1)
        near = np.flatnonzero(wide)[near]
        x.append((scale[near], shift[near]))
    return Joint(z, taper, tuple(names), bands, own, (x[0], x[1]), below)


def sampled(
    scenes: list[dict], warps: Sequence[Warp | None], backs: Sequence[float], line: tuple, dev: Any
) -> tuple[Any, Any]:
    """``launch`` of ``line``, ``(cells, step, origin)`` in the body, through every scene. Scenes that a joint stretches are sampled in bands."""
    import torch

    (rows, cols), (dy, dx), (oy, ox) = line
    at = oy + (np.arange(rows) + 0.5) * dy
    # Pieces of equal height go in one launch: the scene, its first row and its grid.
    groups: dict[int, list[tuple[int, int, dict]]] = {}
    for n, warp in enumerate(warps):
        if warp is None:
            grid = {"cells": (rows, cols), "step": (dy, dx), "origin": (oy - backs[n], ox)}
            groups.setdefault(rows, []).append((n, 0, grid))
            continue
        band = warp.band(at)
        first = np.flatnonzero(np.diff(band, prepend=-2))
        for r0, r1 in zip(first, [*first[1:], rows], strict=True):
            sy, ty = warp.along(int(band[r0]))
            sx, tx = warp.across(at[r0])
            by, on = warp.across(at[r1 - 1]) - (sx, tx)
            by, on = (v / max(r1 - r0 - 1, 1) for v in (by, on))
            grid = {
                "cells": (int(r1 - r0), cols), "step": (dy * sy, dx * sx),
                "origin": ((oy + r0 * dy) * sy + ty - backs[n], ox * sx + tx),
                "slope": (float(ox * by + on), float(dx * by)),
            }  # fmt: skip
            groups.setdefault(int(r1 - r0), []).append((n, int(r0), grid))
    maps = torch.empty((len(scenes), rows, 6, cols), dtype=torch.float32, device=dev)
    labels = torch.empty((len(scenes), rows, cols), dtype=torch.uint8, device=dev)
    for height, held in groups.items():
        m, a = launch([{**scenes[n], **grid} for n, _, grid in held], dev)
        if len(held) == len(scenes) and height == rows:
            return m, a
        which = torch.tensor([[n] for n, _, _ in held], device=dev)
        lines = torch.tensor([[r0] for _, r0, _ in held], device=dev)
        lines = lines + torch.arange(height, device=dev)
        maps[which, lines], labels[which, lines] = m.movedim(1, 2), a
    return maps.movedim(2, 1), labels


def put_in(maps: Any, labels: Any, on: list[int], mark: int, scenes: list[dict], warps: Sequence[Warp], line: tuple) -> None:
    """Replaces the cells marked ``mark`` of the slices ``on`` by what ``scenes`` have there. On the CPU only the box that holds the marks is
    drawn; on CUDA all of ``line`` is, as finding the box would wait for the device."""
    import torch

    (cells, (dy, dx), (oy, ox)), dev = line, labels.device
    r0, c0, (r1, c1) = 0, 0, cells
    if dispatch.by_backend(labels, {"cpu": True, "cuda": False}):
        marked = (labels[on] == mark).numpy()
        some = np.flatnonzero(marked.any((1, 2))).tolist()
        if not some:
            return
        on, scenes, warps = [on[i] for i in some], [scenes[i] for i in some], [warps[i] for i in some]
        rows, cols = (np.flatnonzero(marked.any(a)) for a in ((0, 2), (0, 1)))
        r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    box = ((r1 - r0, c1 - c0), (dy, dx), (oy + r0 * dy, ox + c0 * dx))
    under, own = sampled(scenes, warps, [0.0] * len(on), box, dev)
    k = torch.tensor(on, device=dev)
    here = labels[k, r0:r1, c0:c1] == mark
    maps[k, :, r0:r1, c0:c1] = torch.where(here[:, None], under, maps[k, :, r0:r1, c0:c1])
    labels[k, r0:r1, c0:c1] = torch.where(here, own, labels[k, r0:r1, c0:c1])
