"""Streamlines as an MRtrix track file (``.tck``), written on the host."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from spectramr_io.spatial.grid import Grid

__all__ = ["write_tck"]


def write_tck(path: str | os.PathLike, points: Any, lengths: Any, grid: Grid) -> None:
    """Write the streamlines of :func:`~spectramr_io.diffusion.track` (voxel indices of ``grid``)
    as Float32LE scanner RAS millimetres. A CUDA tensor is copied to the host here."""
    p = np.asarray(points.cpu() if hasattr(points, "cpu") else points, dtype=np.float64)
    n = np.asarray(lengths.cpu() if hasattr(lengths, "cpu") else lengths, dtype=np.int64)
    if p.ndim != 2 or p.shape[1] != 3 or n.ndim != 1 or (n < 1).any() or n.sum() != len(p):
        raise ValueError("write_tck: points must be (P, 3) and lengths positive with sum P")
    world = p @ grid.affine[:3, :3].T + grid.affine[:3, 3]
    # A NaN triplet closes each streamline, an infinite one the file.
    data = np.full((len(p) + len(n) + 1, 3), np.nan, dtype="<f4")
    keep = np.ones(len(data), dtype=bool)
    keep[np.cumsum(n + 1) - 1] = False
    keep[-1] = False
    data[keep] = world
    data[-1] = np.inf
    offset = 0
    while True:
        header = f"mrtrix tracks\ncount: {len(n)}\ndatatype: Float32LE\nfile: . {offset}\nEND\n"
        if len(header) == offset:
            break
        offset = len(header)
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(data.tobytes())
