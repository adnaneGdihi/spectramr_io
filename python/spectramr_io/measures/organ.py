"""Volume, surface area and extents of every label of a label map."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["Organ", "check_labels", "organ_measures"]

# One of each pair of opposite steps to the 26 neighbours.
_STEPS = tuple(s for s in itertools.product((-1, 0, 1), repeat=3) if s > (0, 0, 0))
_SPHERE = 40000  # points that share the sphere among the 13 directions


@dataclass(frozen=True)
class Organ:
    """``extents_mm`` are the widths along the RAS axes and ``principal_mm`` those along the axes of
    the voxel cloud, longest variance first (unit vectors in the rows of ``axes``)."""

    voxels: int
    volume_ml: float
    surface_mm2: float
    centroid_mm: tuple[float, float, float]
    extents_mm: tuple[float, float, float]
    principal_mm: tuple[float, float, float]
    axes: np.ndarray


def check_labels(labels: Any, affine: Any, ndim: int) -> np.ndarray:
    """Raises unless ``labels`` is an integer tensor of ``ndim`` axes and ``affine`` a finite,
    invertible 4x4 matrix; returns the matrix."""
    if labels.is_floating_point() or labels.is_complex() or labels.ndim != ndim:
        raise ValueError(f"labels must be an integer tensor of {ndim} axes")
    m = np.asarray(affine, dtype=np.float64)
    if m.shape != (4, 4) or not np.isfinite(m).all() or abs(np.linalg.det(m[:3, :3])) < 1e-12:
        raise ValueError("affine must be a finite, invertible 4x4 matrix")
    return m


def _weights(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The unit directions of the 13 steps and the share of the sphere nearest to each."""
    vectors = np.array(_STEPS) @ edges.T
    lengths = np.linalg.norm(vectors, axis=1)
    k = np.arange(_SPHERE) + 0.5
    z = 1 - 2 * k / _SPHERE
    angle = k * math.pi * (3 - math.sqrt(5))
    sphere = np.stack([np.sqrt(1 - z**2) * np.cos(angle), np.sqrt(1 - z**2) * np.sin(angle), z], 1)
    nearest = np.abs(sphere @ (vectors / lengths[:, None]).T).argmax(1)
    return np.bincount(nearest, minlength=len(_STEPS)) / _SPHERE, lengths


def _surface(mask: Any, edges: np.ndarray, share: tuple[np.ndarray, np.ndarray]) -> float:
    """Crofton's formula: the surface from the number of times lattice lines in 13 directions cross
    it (Ohser and Muecklich, Statistical Analysis of Microstructures, 2000). ``share`` is
    :func:`_weights` of ``edges``."""
    import torch

    padded = torch.nn.functional.pad(mask, (1, 1, 1, 1, 1, 1))
    weights, lengths = share
    crossings = []
    for step in _STEPS:
        here = tuple(
            slice(max(-d, 0), n - max(d, 0)) for d, n in zip(step, padded.shape, strict=True)
        )
        there = tuple(
            slice(max(d, 0), n + min(d, 0)) for d, n in zip(step, padded.shape, strict=True)
        )
        crossings.append((padded[here] ^ padded[there]).sum())
    counts = torch.stack(crossings).double().cpu().numpy()
    return float(2 * abs(np.linalg.det(edges)) * (weights * counts / lengths).sum())


def _one(mask: Any, affine: np.ndarray, share: tuple[np.ndarray, np.ndarray]) -> Organ:
    import torch

    edges = affine[:3, :3]
    index = mask.nonzero()
    n = len(index)
    low, high = index.amin(0), index.amax(0)
    box = mask[tuple(slice(int(a), int(b) + 1) for a, b in zip(low, high, strict=True))]
    points = index.double() @ torch.as_tensor(edges.T, device=mask.device)
    centre = points.mean(0)
    cloud = points - centre
    # A voxel is a parallelepiped: its own spread belongs to the cloud and to every width.
    covariance = (cloud.T @ cloud / n).cpu().numpy() + edges @ edges.T / 12
    values, vectors = np.linalg.eigh(covariance)
    axes = vectors[:, values.argsort()[::-1]].T

    def widths(directions: np.ndarray) -> tuple[float, float, float]:
        along = points @ torch.as_tensor(directions.T.copy(), device=mask.device)
        span = (along.amax(0) - along.amin(0)).cpu().numpy()
        return tuple(float(v) for v in span + np.abs(directions @ edges).sum(1))

    return Organ(
        voxels=n,
        volume_ml=n * float(abs(np.linalg.det(edges))) / 1000,
        surface_mm2=_surface(box, edges, share),
        centroid_mm=tuple(float(v) for v in centre.cpu().numpy() + affine[:3, 3]),
        extents_mm=widths(np.eye(3)),
        principal_mm=widths(axes),
        axes=axes,
    )


def organ_measures(
    labels: Any, affine: Any, *, ids: Sequence[int] | None = None
) -> dict[int, Organ]:
    """The measures of each label of ``labels (X, Y, Z)`` with the NIfTI ``affine``: those of
    ``ids``, or every value but 0. A label of ``ids`` that is absent raises."""
    import torch

    m = check_labels(labels, affine, 3)
    if ids is None:
        ids = [int(v) for v in torch.unique(labels).tolist() if v != 0]
    share = _weights(m[:3, :3])
    out = {}
    for label in ids:
        mask = labels == label
        if not bool(mask.any()):
            raise ValueError(f"label {label} is not in the map")
        out[int(label)] = _one(mask, m, share)
    return out
