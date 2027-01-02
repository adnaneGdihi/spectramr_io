"""The in-plane voxel size stamped on a subject or a batch."""

from __future__ import annotations

from typing import Any

import torch

__all__ = ["NATIVE_MATRIX_KEY", "VOXEL_SPACING_KEY", "batch_voxel_spacing"]

#: Subject and batch key: ``(row_mm, col_mm)`` float32, stamped when the loader knows it.
VOXEL_SPACING_KEY = "voxel_spacing_mm"

#: Subject and batch key: the ``(H, W)`` matrix before the k-space was truncated.
NATIVE_MATRIX_KEY = "native_matrix"


def batch_voxel_spacing(batch: Any) -> torch.Tensor | None:
    """The batch's ``(B, 2)`` spacings in mm, or ``None`` when the loader stamped none."""
    if not hasattr(batch, "__contains__") or VOXEL_SPACING_KEY not in batch:
        return None
    rows = torch.as_tensor(batch[VOXEL_SPACING_KEY]).to(device="cpu", dtype=torch.float64)
    rows = rows.reshape(-1, 2)
    if not bool((rows > 0).all()):
        raise ValueError(f"batch[{VOXEL_SPACING_KEY!r}] must be positive mm, got {rows.tolist()}")
    return rows
