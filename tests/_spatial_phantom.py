"""A made-up head for the ``spectramr_io.spatial`` tests: brain, dark skull, bright scalp."""

from __future__ import annotations

import numpy as np
import torch
from spectramr_io.spatial import Grid

DEVICES = ("cpu", "cuda")
FLIPPED = np.diag([-1.0, -1.0, 1.0])  # the axes of a NIfTI scan in LPS


def turn(vector) -> np.ndarray:
    """The rotation matrix of a rotation vector (Rodrigues)."""
    v = np.asarray(vector, dtype=np.float64)
    angle = np.linalg.norm(v)
    if angle == 0:
        return np.eye(3)
    x, y, z = v / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def affine(matrix, shift) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = matrix, shift
    return out


def grid(size, spacing, axes=FLIPPED) -> Grid:
    """A grid centred on the origin."""
    m = np.asarray(axes, dtype=np.float64) * np.asarray(spacing, dtype=np.float64)
    return Grid(size, affine(m, -m @ ((np.array(size) - 1) / 2)))


def _inside(p, centre, radii, soft=0.06):
    r = np.sqrt((((p - np.array(centre)) / np.array(radii)) ** 2).sum(-1))
    return 1 / (1 + np.exp(np.minimum((r - 1) / soft * 4, 60)))


def _points(at: Grid, transform):
    index = np.stack(np.meshgrid(*[np.arange(n) for n in at.size], indexing="ij"), -1)
    p = at.points(index)
    return p if transform is None else p @ transform[:3, :3].T + transform[:3, 3]


def _spots():
    """Off-axis blobs: nested ellipsoids alone look the same after some stretches and turns."""
    draw = np.random.default_rng(5)
    return [(draw.uniform(-1, 1, 3) * (38, 50, 42), draw.uniform(6, 14, 3)) for _ in range(24)]


def structures(at: Grid, *, transform=None):
    """Labels 1 to 24 of the blobs of the head (a later blob covers an earlier one), 0 elsewhere."""
    p = _points(at, transform)
    out = np.zeros(at.size, dtype=np.int64)
    for i, (centre, radii) in enumerate(_spots()):
        out[_inside(p, centre, radii) > 0.5] = i + 1
    return torch.tensor(out)


def head(at: Grid, *, contrast: str = "T1", transform=None, noise: int = 0):
    """``(image, brain)`` of the head seen on ``at``, its points moved by ``transform`` first."""
    p = _points(at, transform)
    scalp = _inside(p, (0, 0, 0), (74, 92, 80))
    skull = _inside(p, (0, 0, 0), (68, 86, 74))
    brain = _inside(p, (0, 0, 0), (60, 78, 66))
    parts = [_inside(p, c, r) for c, r in _spots()]
    a, b, c, d = {
        "T1": (0.9, 0.7, (-0.35, 0.2), 0.1),
        "T2": (0.4, 0.5, (0.35, -0.2), 0.1),
    }[contrast]
    image = a * (scalp - skull) + d * (skull - brain) + b * brain
    for i, part in enumerate(parts):
        image = image + c[i % 2] * part
    rng = np.random.default_rng(noise)
    image = np.abs(image + rng.normal(size=image.shape) * 0.01)
    return torch.tensor(image, dtype=torch.float32), torch.tensor(brain > 0.5)


def surface_error(a, b, radius: float = 70.0) -> float:
    """The largest distance in mm between two transforms on a head-sized sphere."""
    p = np.random.default_rng(1).normal(size=(500, 3))
    p = p / np.linalg.norm(p, axis=1, keepdims=True) * radius
    d = np.asarray(a) - np.asarray(b)
    return float(np.linalg.norm(p @ d[:3, :3].T + d[:3, 3], axis=1).max())


def dice(a, b) -> float:
    return float(2 * (a & b).sum() / (a.sum() + b.sum()))
