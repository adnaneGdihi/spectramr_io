"""A round vessel along a path in space: where its cells lie on it, their velocity and the way their
blood has come. ``vessel_volume`` owns the vessels of a patient; this is the geometry of one tube."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["Path", "Tube", "along", "near_path", "profile_gain"]


@dataclass(frozen=True, eq=False)
class Path:
    """The axis of a round vessel, ``points_mm`` ``(m, 3)`` as ``(x, y, z)`` in the frame of the
    patient, in the direction of the blood, with straight pieces between them; give a bend enough
    points, and a radius of curvature above ``radius_mm``."""

    points_mm: Any
    radius_mm: float

    def __post_init__(self) -> None:
        p = np.array(self.points_mm, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError(f"Path points_mm must be (at least 2, 3) finite, got {p.shape}")
        if not (np.linalg.norm(np.diff(p, axis=0), axis=1) > 0).all():
            raise ValueError("Path points_mm holds one point twice in a row")
        if not (math.isfinite(self.radius_mm) and self.radius_mm > 0):
            raise ValueError(f"Path radius_mm must be positive, got {self.radius_mm}")
        object.__setattr__(self, "points_mm", p)

    def dense(self, step_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(s (n,), points (n, 3), unit tangents (n, 3))`` about every ``step_mm``."""
        length = np.concatenate([[0.0], np.linalg.norm(np.diff(self.points_mm, axis=0), axis=1)])
        length = np.cumsum(length)
        s = np.linspace(0.0, length[-1], max(5, math.ceil(length[-1] / step_mm) + 1))
        at = np.stack([np.interp(s, length, c) for c in self.points_mm.T], 1)
        tangent = np.gradient(at, s, axis=0)
        return s, at, tangent / np.linalg.norm(tangent, axis=1, keepdims=True)


@dataclass(frozen=True)
class Tube:
    """The moving cells of one vessel, as ``volume_flow.VolumeFlow`` holds them."""

    cells: Any
    unit: Any
    travel_mm: Any


def profile_gain(r: Any, rho: Any, profile: str) -> Any:
    """The speed at ``r`` (over the radius) in a section scaled by ``rho``, over that on its axis."""
    import torch

    gain = torch.ones_like(r) if profile == "plug" else 1.0 - (r / rho) ** 2
    return torch.where(r <= rho, gain, torch.zeros_like(gain))


def near_path(path: Path, y: Any, x: Any, z: np.ndarray, size: tuple) -> tuple[Any, Any, Any, Any]:
    """``(cells (n,), s (n,), off (3, n), tangent (3, n))`` of the cells whose centre lies in the
    tube: their flat index, their place along the path, the vector from the axis and the direction."""
    import torch

    s, at, tangent = path.dense(min(size) / 2)
    line, direction = (torch.as_tensor(v, device=x.device) for v in (at, tangent))
    length, reach = torch.as_tensor(s, device=x.device), path.radius_mm + min(size)
    kept: list[tuple] = []
    for i, height in enumerate(z.tolist()):
        close = (line[:, 2] - height).abs() <= reach
        some = line[close]
        if not len(some):
            continue
        low, high = some[:, :2].amin(0) - reach, some[:, :2].amax(0) + reach
        box = (x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1])
        index = box.flatten().nonzero()[:, 0]
        where = torch.stack([x.flatten()[index], y.flatten()[index]], 1)
        where = torch.cat([where, torch.full_like(where[:, :1], height)], 1)
        if not len(index):
            continue
        nearest = torch.cdist(where, some).argmin(1)
        t, delta = direction[close][nearest], where - some[nearest]
        ahead = (delta * t).sum(1)
        off = delta - ahead[:, None] * t
        place = length[close][nearest] + ahead
        inside = (off.norm(dim=1) <= path.radius_mm) & (place >= 0) & (place <= s[-1])
        # Far from its nearest point a cell lies past the piece of the path that this layer sees.
        inside &= ahead.abs() <= min(size)
        kept.append((index[inside] + i * x.numel(), place[inside], off[inside], t[inside]))
    if not kept:
        none = length.new_zeros((3, 0))
        return torch.zeros(0, dtype=torch.int64, device=x.device), none[0], none, none
    cells, place, off, t = (torch.cat(v) for v in zip(*kept, strict=True))
    return cells, place, off.T, t.T


def _entries(z: np.ndarray, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """For every point of a path at heights ``z`` the point where it last came into the slab, and
    whether it came from outside. A point beyond the slab belongs to the nearest stretch within."""
    inside = (z >= low) & (z <= high)
    if not inside.any():
        return np.zeros(len(z), int), np.zeros(len(z), bool)
    within = np.flatnonzero(inside)
    begins = within[np.concatenate([[True], np.diff(within) > 1])]
    at = np.arange(len(z))
    right = np.clip(np.searchsorted(within, at), 0, len(within) - 1)
    left = np.maximum(right - 1, 0)
    near = np.where(np.abs(within[left] - at) < np.abs(within[right] - at), left, right)
    start = begins[np.searchsorted(begins, within[near], side="right") - 1]
    return start, start > 0


def _held(
    at: np.ndarray, tangent: np.ndarray, reach: np.ndarray, z: tuple[float, float], profile: str
) -> np.ndarray:
    """The share of the flow through the section at every point ``at`` of the axis that lies in the
    slab ``z``: the slab cuts a tilted section in part. ``reach`` is the radius of the core there."""
    r = (np.arange(16) + 0.5) / 16
    weight = r * (1.0 if profile == "plug" else 1.0 - r**2)
    turn = np.cos(2 * math.pi * (np.arange(32) + 0.5) / 32)
    lean = np.sqrt(np.clip(1.0 - tangent[:, 2] ** 2, 0.0, 1.0)) * reach
    height = at[:, 2, None, None] + lean[:, None, None] * r[:, None] * turn
    inside = ((height >= z[0]) & (height <= z[1])).mean(axis=2)
    return inside @ weight / weight.sum()


def _carried(s: Any, flow: Any, line: np.ndarray, held: np.ndarray, width: float) -> Any:
    """What the speeds at ``s`` are scaled by so that every section carries the flow of the vessel.
    ``flow`` is each cell's share of it times its length, ``held`` what the slab holds of the section
    at every point of ``line``; sections are hats of half width ``width``."""
    import torch

    step = width / 4
    node = np.arange(0.0, line[-1] + step, step)
    at, there, held = (torch.as_tensor(v, device=s.device) for v in (node, line, held))
    hat = lambda v: (1.0 - (at[:, None] - v).abs() / width).clamp_min(0.0)  # noqa: E731
    have, want = hat(s) @ flow, hat(there) @ held * (line[1] - line[0])
    ratio = torch.where((have > 0) & (want > 0), want / have.clamp_min(1e-12), 1.0)
    low = (s / step).long().clamp(0, len(node) - 2)
    part = s / step - low
    return ratio[low] * (1 - part) + ratio[low + 1] * part


def along(
    path: Path, y: Any, x: Any, z: np.ndarray, size: tuple, *, profile: str, jet: Any = None
) -> Tube:
    """The moving cells of ``path`` in layers at ``z``, cells of ``size`` ``(x, y, z)`` mm, with the
    stenosis ``jet``."""
    import torch

    cells, s, off, tangent = near_path(path, y, x, z, size)
    if not len(cells):
        return Tube(cells, off.float(), off[:2])
    line, at, directions = path.dense(min(size) / 2)
    throat = line[-1] / 2 if jet is None or jet.centre_mm is None else jet.centre_mm
    host = s.cpu().numpy()
    rho, slope = np.ones_like(host), np.zeros_like(host)
    area = np.ones_like(line)
    if jet is not None:
        rho, slope = jet.scale(host - throat)
        area = jet.scale(line - throat)[0] ** 2
    rho, slope = (torch.as_tensor(v, device=s.device) for v in (rho, slope))
    gain = profile_gain(off.norm(dim=0) / path.radius_mm, rho, profile)
    speed = gain / rho**2
    faces = (float(z[0]) - size[2] / 2, float(z[-1]) + size[2] / 2)
    full = math.pi * path.radius_mm**2 * (1.0 if profile == "plug" else 0.5)
    held = _held(at, directions, path.radius_mm * np.sqrt(area), faces, profile)
    width = max(4 * max(size), path.radius_mm)
    speed = speed * _carried(s, speed * math.prod(size) / full, line, held, width)
    unit = speed * (tangent + off * (slope / rho))
    # The way of the blood: the area it passed since it came in, over its share of the speed.
    passed = np.concatenate([[0.0], np.cumsum((area[1:] + area[:-1]) / 2 * np.diff(line))])
    start, fresh = _entries(at[:, 2], *faces)
    here = np.clip(np.searchsorted(line, host), 0, len(line) - 1)
    half = (tangent.abs() * tangent.new_tensor(size)[:, None]).sum(0).cpu().numpy() / 2
    way = np.stack([np.interp(host + v, line, passed) for v in (-half, half)]) - passed[start[here]]
    way = np.maximum(way, 0.0)
    way[1] = np.maximum(way[1], way[0] + 1e-3 * min(size))
    way = torch.as_tensor(np.where(fresh[here], way, np.inf), device=s.device)
    moving = gain > 0
    return Tube(cells[moving], unit[:, moving].float(), way[:, moving] / gain[moving])
