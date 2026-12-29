"""A round vessel along a path in space: where its cells lie on it, their velocity and the way their
blood has come. ``vessel_volume`` owns the vessels of a patient; this is the geometry of one tube."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.turbulence import Wake

__all__ = ["Path", "Tube", "along", "cells_across", "cerebral_paths", "near_path", "profile_gain"]

#: Heights closer than this to a face of the slab are on it, mm.
_GRAZE = 1e-6
#: Points of streamlines held at once.
_POINTS = 1 << 22


@dataclass(frozen=True, eq=False)
class Path:
    """The axis of a round vessel, ``points_mm`` ``(m, 3)`` as ``(x, y, z)`` in the frame of the
    patient, in the direction of the blood, with straight pieces between them; give a bend enough
    points, and a radius of curvature above ``radius_mm``. ``scale`` ``(m,)`` is the radius at each point over ``radius_mm``,
    straight in between, for a vessel that tapers or widens; speeds are those where it is 1. None: the same all along."""

    points_mm: Any
    radius_mm: float
    scale: Any = None

    def __post_init__(self) -> None:
        p = np.array(self.points_mm, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError(f"Path points_mm must be (at least 2, 3) finite, got {p.shape}")
        if not (np.linalg.norm(np.diff(p, axis=0), axis=1) > 0).all():
            raise ValueError("Path points_mm holds one point twice in a row")
        if not (math.isfinite(self.radius_mm) and self.radius_mm > 0):
            raise ValueError(f"Path radius_mm must be positive, got {self.radius_mm}")
        object.__setattr__(self, "points_mm", p)
        if self.scale is None:
            return
        w = np.array(self.scale, dtype=np.float64)
        if w.shape != (len(p),) or not np.isfinite(w).all() or not (w > 0).all():
            raise ValueError(
                f"Path scale must be {len(p)} positive numbers, one to a point, got {self.scale}"
            )
        object.__setattr__(self, "scale", w)

    @property
    def places_mm(self) -> np.ndarray:
        """The way along the axis to each point."""
        step = np.linalg.norm(np.diff(self.points_mm, axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(step)])

    def scale_at(self, s: Any) -> np.ndarray:
        """The radius at the places ``s`` over ``radius_mm``."""
        if self.scale is None:
            return np.ones_like(np.asarray(s, dtype=np.float64))
        return np.interp(s, self.places_mm, self.scale)

    @property
    def widest_mm(self) -> float:
        """The largest radius."""
        return self.radius_mm if self.scale is None else self.radius_mm * float(self.scale.max())

    def record(self) -> list:
        """What defines the path, as plain values."""
        own = [self.points_mm.tolist(), self.radius_mm]
        return own if self.scale is None else [*own, self.scale.tolist()]

    def dense(self, step_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(s (n,), points (n, 3), unit tangents (n, 3))`` about every ``step_mm``."""
        length = self.places_mm
        s = np.linspace(0.0, length[-1], max(5, math.ceil(length[-1] / step_mm) + 1))
        at = np.stack([np.interp(s, length, c) for c in self.points_mm.T], 1)
        tangent = np.gradient(at, s, axis=0)
        return s, at, tangent / np.linalg.norm(tangent, axis=1, keepdims=True)


def cerebral_paths(semi_axes_mm: Any) -> dict[str, Path]:
    """The large vessels of a brain with the pial half axes ``(x, y, z)``; the places are ASSUMPTIONS."""
    ax, ay, az = semi_axes_mm
    bend = 0.12 * ax
    turn = np.linspace(0.0, math.pi / 2, 24)
    middle = np.stack(
        [0.2 * ax + bend * (1 - np.cos(turn)), 0 * turn - 7.0, bend * np.sin(turn) - bend], 1
    )
    middle = np.vstack([[0.2 * ax, -7.0, -0.6 * az], middle, [0.68 * ax + 2.5, -7.0, 0.0]])
    height = np.linspace(0.8 * az, -0.6 * az, 57)
    behind = ay * np.sqrt(1 - (height / az) ** 2) - 2.0
    return {
        "middle_cerebral_left": Path(middle, 2.5),
        "middle_cerebral_right": Path(middle * [-1.0, 1.0, 1.0], 2.5),
        "anterior_cerebral": Path([[0.0, -0.45 * ay, -0.3 * az], [0.0, -0.45 * ay, 0.8 * az]], 2.0),
        "sagittal_sinus": Path(np.stack([0 * height, behind, height], 1), 4.5),
    }


@dataclass(frozen=True)
class Tube:
    """The moving cells of one vessel, as ``volume_flow.VolumeFlow`` holds them. ``gain`` and ``stored`` are
    those of ``vessel_wall.Wall``, ``part`` the part of a net, ``waves`` the ``vessel_waves.RowWaves`` of
    a net whose branches have waveforms of their own."""

    cells: Any
    unit: Any
    travel_mm: Any
    onward_mm: Any = None
    wakes: tuple[Wake, ...] = ()
    gain: Any = None
    stored: Any = None
    part: Any = None
    waves: Any = None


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
    length, reach = torch.as_tensor(s, device=x.device), path.widest_mm + min(size)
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
        inside = (off.norm(dim=1) <= _radius(path, place)) & (place >= 0) & (place <= s[-1])
        # Far from its nearest point a cell lies past the piece of the path that this layer sees.
        inside &= ahead.abs() <= min(size)
        kept.append((index[inside] + i * x.numel(), place[inside], off[inside], t[inside]))
    if not kept:
        none = length.new_zeros((3, 0))
        return torch.zeros(0, dtype=torch.int64, device=x.device), none[0], none, none
    cells, place, off, t = (torch.cat(v) for v in zip(*kept, strict=True))
    return cells, place, off.T, t.T


def _radius(path: Path, place: Any) -> Any:
    """The radius at ``place``, a tensor where it changes along the path."""
    import torch

    if path.scale is None:
        return path.radius_mm
    wide = path.scale_at(place.cpu().numpy())
    return path.radius_mm * torch.as_tensor(wide, device=place.device, dtype=place.dtype)


def _frame(tangent: np.ndarray) -> np.ndarray:
    """``(2, n, 3)``: two unit vectors across the path that turn with it and not about it, so that a
    streamline keeps its place between them."""
    first = np.cross(tangent[0], np.eye(3)[np.abs(tangent[0]).argmin()])
    rows = [first / np.linalg.norm(first)]
    for t in tangent[1:]:
        v = rows[-1] - (rows[-1] @ t) * t
        rows.append(v / np.linalg.norm(v))
    return np.stack([np.stack(rows), np.cross(tangent, np.stack(rows))])


def _held(
    at: np.ndarray, frame: np.ndarray, reach: np.ndarray, box: np.ndarray, profile: str
) -> np.ndarray:
    """The share of the flow through the section at every point ``at`` of the axis that lies in the
    grid ``box`` ``(low, high)``: a face or a side may cut a section in part. ``reach`` is the radius
    of the core there."""
    r = (np.arange(16) + 0.5) / 16
    weight = r * (1.0 if profile == "plug" else 1.0 - r**2)
    turn = 2 * math.pi * (np.arange(32) + 0.5) / 32
    circle = np.cos(turn)[:, None] * frame[0][:, None] + np.sin(turn)[:, None] * frame[1][:, None]
    points = at[:, None, None] + (reach[:, None] * r)[:, :, None, None] * circle[:, None]
    inside = ((points >= box[0]) & (points <= box[1])).all(axis=3).mean(axis=2)
    return inside @ weight / weight.sum()


def _carried(s: Any, flow: Any, line: np.ndarray, held: np.ndarray, width: float) -> Any:
    """What the speeds at ``s`` are scaled by so that every section carries the flow of the vessel.
    ``flow`` is each cell's share of it times its length, ``held`` what the grid holds of the section
    at every point of ``line``; sections are hats of half width ``width``."""
    import torch

    step = width / 4
    node = np.arange(0.0, line[-1] + step, step)
    # Where the path itself ends in the grid the first cell may begin off its end by half a cell, so
    # the ends take the value one width away from them.
    low, high = width * (held[0] > 0), line[-1] - width * (held[-1] > 0)
    node = np.clip(node, low, high) if low < high else np.full_like(node, line[-1] / 2)
    at, there, held = (torch.as_tensor(v, device=s.device) for v in (node, line, held))
    hat = lambda v: (1.0 - (at[:, None] - v).abs() / width).clamp_min(0.0)  # noqa: E731
    have, want = hat(s) @ flow, hat(there) @ held * (line[1] - line[0])
    ratio = torch.where((have > 0) & (want > 0), want / have.clamp_min(1e-12), 1.0)
    below = (s / step).long().clamp(0, len(node) - 2)
    part = s / step - below
    return ratio[below] * (1 - part) + ratio[below + 1] * part


@dataclass(frozen=True)
class _Ways:
    """The streamlines of a tube: a cell keeps its place ``a`` ``(2, n)``, in units of the scale of
    the section, between the vectors of ``_frame``. All over the points of ``line``: ``height`` of the
    axis, ``up`` ``(2, points)`` the height of the vectors times the scale, ``passed`` the way of the
    axis times the area."""

    line: Any
    height: Any
    up: Any
    passed: Any
    faces: tuple[float, float]

    @classmethod
    def of(
        cls, line: np.ndarray, at: np.ndarray, directions: np.ndarray, frame: np.ndarray,
        wide: np.ndarray, passed: np.ndarray, radius: float, faces: tuple, device: Any,
    ) -> _Ways:  # fmt: skip
        """Of the axis ``at`` at ``line``, run from its first point on, with the scale ``wide``."""
        import torch

        up = wide * frame[:, :, 2]
        before = _before(at[0, 2], directions[0, 2], radius, faces)
        if before > 0:  # the vessel goes straight on beyond its first point, until all is outside
            line = np.concatenate([[-before], line])
            passed = np.concatenate([[-before], passed])
            at = np.vstack([at[0] - before * directions[0], at])
            up = np.hstack([up[:, :1], up])
        rows = (torch.as_tensor(v.copy(), device=device) for v in (line, at[:, 2], up, passed))
        return cls(*rows, faces)

    def since(self, s: Any, a: Any) -> tuple[Any, Any]:
        """What has passed since the streamline at ``s`` came into the slab, infinite where it never
        was outside, and whether it had been in the slab before that."""
        import torch

        size = max(1, _POINTS // len(self.line))
        rows = [self._since(*v) for v in zip(s.split(size), a.split(size, 1), strict=True)]
        way, again = (torch.cat(v) for v in zip(*rows, strict=True))
        return way, again

    def _since(self, s: Any, a: Any) -> tuple[Any, Any]:
        import torch

        low, high = self.faces
        height = self.height + a.T @ self.up
        outside = (height < low - _GRAZE) | (height > high + _GRAZE)
        index = torch.arange(len(self.line), device=s.device)
        here = (torch.searchsorted(self.line, s, right=True) - 1).clamp(0, len(index) - 2)
        behind = index <= here[:, None]
        last = torch.where(outside & behind, index, -1).amax(1)
        from_ = last.clamp_min(0)
        again = (behind & ~outside & (index < last[:, None])).any(1)
        # Where the height passes the face between two points of the path.
        one, two = (height.gather(1, (from_ + i)[:, None])[:, 0] for i in (0, 1))
        rise = two - one
        rise = torch.where(rise.abs() < _GRAZE, _GRAZE, rise)
        share = ((torch.where(one < low, low, high) - one) / rise).clamp(0.0, 1.0)
        entry = torch.lerp(self.passed[from_], self.passed[from_ + 1], share)
        part = (s - self.line[here]) / (self.line[here + 1] - self.line[here])
        way = torch.lerp(self.passed[here], self.passed[here + 1], part) - entry
        return torch.where(last >= 0, way.clamp_min(0.0), math.inf), again


def cells_across(path: Path, z: tuple[float, float], size: tuple) -> float:
    """The least number of cells of ``size`` per diameter of ``path`` between the heights ``z``: the
    root of the cells of a section times 4 / pi."""
    _, at, tangent = path.dense(min(size) / 2)
    seen = (at[:, 2] >= z[0]) & (at[:, 2] <= z[1])
    if not seen.any():
        return math.inf
    face = math.prod(size) / (np.abs(tangent[seen]) @ np.asarray(size))
    wide = path.scale_at(np.linspace(0.0, path.places_mm[-1], len(at)))[seen]
    return float(2 * path.radius_mm / math.sqrt((face / wide**2).max()))


def along(
    path: Path, y: Any, x: Any, z: np.ndarray, size: tuple, *, profile: str, jet: Any = None,
    carry: bool = True, onward: bool = False,
) -> Tube:  # fmt: skip
    """The moving cells of ``path`` in layers at ``z``, cells of ``size`` ``(x, y, z)`` mm, with the
    stenosis ``jet``. With ``carry`` the speeds are scaled so that the cells of every section carry the
    flow of the round vessel; without, a cell has the speed at its centre. ``onward`` adds the way of the
    blood to the face it leaves by, for a flow that reverses."""
    import torch

    cells, s, off, tangent = near_path(path, y, x, z, size)
    if not len(cells):
        return Tube(cells, off.float(), off[:2], off[:2] if onward else None, (), s, s)

    def on(v: Any) -> Any:
        return torch.as_tensor(v, device=s.device)

    line, at, directions = path.dense(min(size) / 2)
    frame = _frame(directions)
    throat = line[-1] / 2 if jet is None or jet.centre_mm is None else jet.centre_mm
    host = s.cpu().numpy()
    rho, slope, wide = np.ones_like(host), np.zeros_like(host), np.ones_like(line)
    if jet is not None:
        rho, slope = jet.scale(host - throat)
        wide = jet.scale(line - throat)[0]
    if path.scale is not None:
        taper, step = path.scale_at(host), 0.5 * (line[1] - line[0])
        turn = (path.scale_at(host + step) - path.scale_at(host - step)) / (2 * step)
        slope, rho, wide = slope * taper + rho * turn, rho * taper, wide * path.scale_at(line)
    rho, slope = on(rho), on(slope)
    gain = profile_gain(off.norm(dim=0) / path.radius_mm, rho, profile)
    speed = gain / rho**2
    faces = (float(z[0]) - size[2] / 2, float(z[-1]) + size[2] / 2)
    ends = [
        [float(v.min()) - d / 2, float(v.max()) + d / 2] for v, d in ((x, size[0]), (y, size[1]))
    ]
    box = np.array([*ends, faces]).T
    if carry:
        full = math.pi * path.radius_mm**2 * (1.0 if profile == "plug" else 0.5)
        held = _held(at, frame, path.radius_mm * wide, box, profile)
        width = max(4 * max(size), path.widest_mm)
        speed = speed * _carried(s, speed * math.prod(size) / full, line, held, width)
    wakes = ()
    if jet is not None:
        mean = 1.0 if profile == "plug" else 0.5
        wakes = (Wake(jet.vessel, cells, s - throat, 2 * path.radius_mm, jet.narrowing, 1.0, mean),)
    moving = gain > 0
    unit = (speed * (tangent + off * (slope / rho)))[:, moving].float()
    s, off, t, rho = s[moving], off[:, moving], tangent[:, moving], rho[moving]
    # The way of the blood: the area it passed since it came in, over its share of the speed.
    passed = np.concatenate(
        [[0.0], np.cumsum((wide[1:] ** 2 + wide[:-1] ** 2) / 2 * np.diff(line))]
    )
    s_axes = [t[a] * d / 2 for a, d in enumerate(size)]
    nearest = torch.searchsorted(on(line), s).clamp_max(len(line) - 1)
    across = on(frame)[:, nearest]  # (2, n, 3)
    place = (across * off.T).sum(2) / rho
    aside = [across[:, :, a] * d / 2 / rho for a, d in enumerate(size)]
    ends = path.widest_mm + max(size), faces, s.device
    ways = _Ways.of(line, at, directions, frame, wide, passed, *ends)
    travel = _span(ways, s, place, s_axes, aside, size) / gain[moving]
    ahead = None
    if onward:  # the same path run backwards
        length = line[-1]
        back = _Ways.of(
            length - line[::-1], at[::-1], -directions[::-1], frame[:, ::-1], wide[::-1],
            passed[-1] - passed[::-1], *ends,
        )  # fmt: skip
        turned = [-v for v in s_axes]
        ahead = _span(back, length - s, place, turned, aside, size) / gain[moving]
    mean = 1.0 if profile == "plug" else 0.5
    stored = ((s.amin() + s.amax()) / 2 - s) / (10.0 * mean)
    return Tube(cells[moving], unit, travel, ahead, wakes, gain[moving], stored)


def _span(ways: _Ways, s: Any, place: Any, s_axes: list, aside: list, size: tuple) -> Any:
    """``(2, n)``: the ways of the cells at ``s`` and ``place`` to their near and their far end, which
    lie between their faces along x, y and z."""
    import torch

    way, again = ways.since(s, place)
    if bool(again.any()):
        raise ValueError(
            "a path leaves the slab and comes back, with blood that partly recovered outside; smooth a "
            "noisy centreline, or end the path where it leaves and give the part that returns as a path "
            "of its own (fresh blood)"
        )
    half = torch.zeros_like(way)
    for ds, da in zip(s_axes, aside, strict=True):
        span = (ways.since(s + ds, place + da)[0] - ways.since(s - ds, place - da)[0]).abs() / 2
        half += torch.where(span.isfinite(), span, ds.abs())
    near = (way - half).clamp_min(0.0)
    far = torch.maximum(way + half, near + 1e-3 * min(size))
    return torch.stack([near, far])


def _before(z: float, up: float, radius: float, faces: tuple[float, float]) -> float:
    """How far a path that begins at ``z`` outside the slab goes on backwards until its whole section
    is outside; 0 where it runs along the face or begins inside."""
    beyond = faces[0] - z if up > 0 else z - faces[1]
    if beyond < 0 or abs(up) < 1e-6:
        return 0.0
    return max(0.0, 1.01 * radius * math.sqrt(max(0.0, 1 - up * up)) - beyond) / abs(up)
