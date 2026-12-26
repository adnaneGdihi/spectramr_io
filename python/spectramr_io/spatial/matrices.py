"""Affine transforms as ``4x4`` LPS matrices: combine, invert, and ITK's text file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["as_matrix", "compose", "invert", "load_transform", "save_transform"]

_HEAD = "#Insight Transform File V1.0"
_KIND = "AffineTransform_double_3_3"


def as_matrix(transform: Any) -> np.ndarray:
    """``transform`` as a checked float64 matrix; ``None`` is the identity."""
    m = np.eye(4) if transform is None else np.array(transform, dtype=np.float64)
    if m.shape != (4, 4) or not np.isfinite(m).all() or (m[3] != (0, 0, 0, 1)).any():
        raise ValueError("a transform is a finite 4x4 matrix whose last row is (0, 0, 0, 1)")
    if abs(np.linalg.det(m[:3, :3])) < 1e-12:
        raise ValueError("the transform is not invertible")
    return m


def compose(*transforms: Any) -> np.ndarray:
    """One transform that applies ``transforms`` from first to last."""
    out = np.eye(4)
    for t in transforms:
        out = as_matrix(t) @ out
    return out


def invert(transform: Any) -> np.ndarray:
    """The transform from the moving image back to the fixed one."""
    m = as_matrix(transform)
    out = np.eye(4)
    out[:3, :3] = np.linalg.inv(m[:3, :3])
    out[:3, 3] = -out[:3, :3] @ m[:3, 3]
    return out


def save_transform(path: str | Path, transform: Any) -> None:
    """Writes ITK's text transform (``.tfm`` or ``.txt``), which SimpleITK and ANTs read."""
    path = Path(path)
    if path.suffix not in (".tfm", ".txt"):
        raise ValueError(f"ITK text transforms end in .tfm or .txt, got {path.name!r}")
    m = as_matrix(transform)
    values = " ".join(repr(float(v)) for v in (*m[:3, :3].ravel(), *m[:3, 3]))
    path.write_text(
        f"{_HEAD}\n#Transform 0\nTransform: {_KIND}\nParameters: {values}\nFixedParameters: 0 0 0\n"
    )


def load_transform(path: str | Path) -> np.ndarray:
    """Reads one ITK affine text transform, with its centre folded in."""
    lines = Path(path).read_text().splitlines()
    if not lines or lines[0].strip() != _HEAD:
        raise ValueError(f"{path}: not an ITK text transform")
    pairs = [line.split(":", 1) for line in lines if ":" in line and not line.startswith("#")]
    kinds = [v.strip() for k, v in pairs if k == "Transform"]
    if len(kinds) != 1 or not kinds[0].startswith(
        ("AffineTransform_", "MatrixOffsetTransformBase_")
    ):
        raise ValueError(f"{path}: holds {kinds}; only one affine transform can be read")
    fields = {k: [float(x) for x in v.split()] for k, v in pairs if k != "Transform"}
    p, c = np.array(fields["Parameters"]), np.array(fields["FixedParameters"][:3])
    if p.size != 12:
        raise ValueError(f"{path}: an affine transform has 12 parameters, got {p.size}")
    m = np.eye(4)
    m[:3, :3] = p[:9].reshape(3, 3)
    m[:3, 3] = p[9:] + c - m[:3, :3] @ c
    return as_matrix(m)
