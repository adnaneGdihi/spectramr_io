"""The cells of an object that moves while a sequence plays, as the spins of ``spin_engine``. SIMULATED.

The object goes on along z beyond a slice, with the tissue of its cells. A turned object keeps the size of its cells for
the coherences that a gradient dephases within one, which is why ``spin_physics.MAX_TURN_DEG`` bounds the turns.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io import scanner_errors
from spectramr_io.dispatch import exact_products
from spectramr_io.spin_engine import Part
from spectramr_io.spin_scene import Layer, Scene, _chunks, _frequency, _read, pulses_of, tissue
from spectramr_io.spin_travel import Along

__all__ = ["moving_parts"]


def _placed(points: Any, turn: np.ndarray, shift: np.ndarray) -> Any:
    """``points`` ``(p, 3)`` m of the object where the scanner has them."""
    with exact_products(points):
        return points @ points.new_tensor(turn).mT + points.new_tensor(shift)


def _seen_fields(layer: Layer, xyz_mm: Any, stack: Any) -> Any:
    """``stack`` ``(n, L, h, w)`` at the points ``(p, 3)`` mm: ``(n, p)`` float64."""
    return scanner_errors.field_at(stack, xyz_mm.mT[None].float(), layer.grid)[0].double()


@dataclass(frozen=True)
class _View:
    """What the spins at ``origin`` and the cells at ``body`` ``(n, 3)`` m of the object see of the scanner in the pose
    ``(turn, shift m)``. ``b0``, ``b1`` ``(1, L, h, w)`` and the parts of the coils ``ri`` are None where they are even;
    ``plane_m`` is the height of a slice whose bins hold their own places."""

    layer: Layer
    origin: Any
    body: Any
    still: Any
    b0: Any
    b1: Any
    ri: Any
    plane_m: float | None

    def _seen(self, stack: Any, points: Any, turn: np.ndarray, shift: np.ndarray) -> Any:
        if stack is None:
            return None
        return _seen_fields(self.layer, 1e3 * _placed(points, turn, shift), stack)

    def spins(self, name: str, turn: np.ndarray, shift: np.ndarray) -> Any:
        """``(spin,)`` of the field ``name``, or None."""
        found = self._seen(getattr(self, name), self.origin, turn, shift)
        return None if found is None else found[0]

    def cells(self, turn: np.ndarray, shift: np.ndarray) -> Any:
        """``(cell,)`` B0 in Hz, or None."""
        found = self._seen(self.b0, self.body, turn, shift)
        return None if found is None else found[0]

    def coils(self, turn: np.ndarray, shift: np.ndarray) -> Any:
        """``(coil, cell)``."""
        import torch

        found = self._seen(self.ri, self.body, turn, shift)
        if found is None:
            return self.still
        parts = found.unflatten(0, (-1, 2))
        return torch.complex(parts[:, 0].float(), parts[:, 1].float())

    def places(self, turn: np.ndarray, shift: np.ndarray) -> Any:
        """``(cell, 3)`` m."""
        import torch

        there = _placed(self.body, turn, shift)
        if self.plane_m is None:
            return there
        return torch.cat((there[:, :2], torch.full_like(there[:, 2:], self.plane_m)), 1)


def moving_parts(scene: Scene, layer: Layer, at: Any, volume: bool) -> Iterator[Part]:
    """The cells ``at`` of ``layer`` on the ``MotionPath`` of the scene. In a slice the object goes on along z."""
    import torch

    path = scene.physics.path
    made, first, families, line = tissue(layer, at, scene)
    count, b0, b1, coils = families.shape[1], *layer.fields
    turns = bool(np.any(path.rotation_deg))
    uneven = [bool((v != v.flatten()[0]).any()) for v in (b0, b1)]
    where = layer.where.double().flatten(1)[:, at].mT
    own = _frequency(layer.maps, at, scene.field_t)
    z = np.zeros(1) if volume else _window(scene, path, layer.where)
    bins, tilts = len(z), path.tilts and not volume
    offsets = torch.as_tensor(z, device=at.device)
    grid = torch.stack((0 * offsets, 0 * offsets, offsets), 1)
    if tilts or turns or any(uneven):
        column = torch.arange(len(at), device=at.device)
        key = column
    else:
        rows = torch.cat(
            (torch.stack((first.double(), own if line is not None else 0 * own), 1), families), 1
        )
        kinds, column = torch.unique(rows, dim=0, return_inverse=True)
        key = torch.empty(len(kinds), dtype=torch.long, device=at.device)
        key[column] = torch.arange(len(at), device=at.device)  # any of the cells stands for all
    flat = b0.flatten()[0].double()
    ri = torch.view_as_real(coils.resolve_conj().contiguous()).movedim(-1, 1).flatten(0, 1)
    varied = bool((coils != coils[:, :1, :1, :1]).any())

    for some in _chunks(len(key), count * bins, made.m0.shape[1], scene.held):
        mine = key[some]
        origin = (where[mine][:, None, None] + grid).expand(-1, count, -1, -1).flatten(0, 2) * 1e-3
        of = (first[mine][:, None] + torch.arange(count, device=at.device))[..., None]
        of = of.expand(-1, -1, bins).flatten()
        weight = (families[mine][..., None] * scene.share).expand(-1, -1, bins).flatten().float()
        chosen = torch.nonzero((column >= some.start) & (column < some.stop)).flatten()
        col = column[chosen] - some.start
        body, size = where[chosen] * 1e-3, count * bins
        cells = _read(
            layer, at[chosen], column=col, xyz=body, hz=own[chosen] + (0.0 if uneven[0] else flat)
        )
        if tilts:  # every bin is read where it lies
            size = 1
            along = torch.arange(count * bins, device=at.device)
            many = lambda v: v.repeat_interleave(count * bins, -1)  # noqa: E731
            cells = replace(
                cells, column=(col[:, None] * count * bins + along).flatten(), pd=many(cells.pd), hz=many(cells.hz),
                coils=many(cells.coils), t2_prime=None if cells.t2_prime is None else many(cells.t2_prime),
            )  # fmt: skip
            body = origin.unflatten(0, (len(mine), -1))[col].flatten(0, 1)
        cells = replace(cells, features=torch.cat((body, torch.ones_like(body[:, :1])), 1))

        view = _View(
            layer, origin, body, cells.coils, b0[None] if uneven[0] else None, b1[None] if uneven[1] else None,
            ri if varied else None, None if volume or tilts else scene.centre_mm * 1e-3,
        )  # fmt: skip
        travel = Along(
            cells, origin, b1.flatten()[0].double().expand(len(of)), seq=scene.seq, path=path, starts=scene.starts,
            periods=scene.periods, readouts=scene.readouts, centre_m=scene.centre_mm * 1e-3, view=view,
        )  # fmt: skip
        hz = own[mine].repeat_interleave(count * bins) + (0.0 if uneven[0] else flat)
        pulses = pulses_of(scene, layer, made, of, line, hz, travel.b1(0), origin[:, 2])
        yield Part(made, of, weight, size, pulses, travel, scene.physics.label)


def _window(scene: Scene, path: Any, where: Any) -> np.ndarray:
    """The bins along z, mm from the slice in the object at rest, that some pose brings into the slice."""
    turn, shift = path.at(path.times_s)
    corner = np.array([float(v) for v in where[:2].abs().amax((1, 2))])
    way = np.dot(np.abs(turn[:, 2, :2]), corner) + np.abs(turn[:, 2, 2] - 1) * abs(scene.centre_mm)
    low, high = float((shift[:, 2] - way).min()), float((shift[:, 2] + way).max())
    dz, bins = scene.bin_mm, len(scene.z_mm)
    before, after = (math.ceil(max(0.0, v) / dz - 1e-9) for v in (high, -low))
    return (np.arange(-before, bins + after) + 0.5) * dz - 0.5 * bins * dz
