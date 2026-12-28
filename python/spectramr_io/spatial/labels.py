"""Labels of an atlas: carried through a transform, fused from several atlases, and summarised.

No float scatter-add: on CUDA every function gives the same result from run to run."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from spectramr_io.spatial.grid import Grid
from spectramr_io.spatial.local_correlation import local_correlation
from spectramr_io.spatial.register import scaled
from spectramr_io.spatial.resample import resample_to

__all__ = ["fuse_labels", "region_statistics", "transfer_labels"]

_AT_ONCE = 8  # labels resampled in one call, which bounds the memory


def _check_labels(labels: Any, what: str) -> Any:
    """The sorted label values of ``labels``, which must be whole numbers."""
    values = labels.unique()
    if values.is_floating_point() and bool((values != values.round()).any()):
        raise ValueError(f"{what} must hold whole numbers")
    return values


def transfer_labels(
    labels: Any,
    grid: Grid,
    reference: Grid,
    transform: Any = None,
    *,
    displacement: Any = None,
    method: str = "linear",
) -> Any:
    """``labels`` ``(X, Y, Z)`` on ``grid``, carried onto ``reference``; the arguments are those of
    ``resample_to``.

    ``linear`` resamples each label's indicator linearly and takes the largest at each voxel (ties
    go to the lowest value), which gives smoother borders than ``nearest``. Outside the atlas the
    label is 0.
    """
    import torch

    if method not in ("linear", "nearest"):
        raise ValueError(f"method must be 'linear' or 'nearest', got {method!r}")
    if labels.ndim != 3:
        raise ValueError(f"labels must be (X, Y, Z), got {tuple(labels.shape)}")
    values = _check_labels(labels, "labels")

    def carry(x: Any, interpolation: str) -> Any:
        return resample_to(
            x, grid, reference, transform, displacement=displacement, interpolation=interpolation
        )

    if method == "nearest":
        return carry(labels.float(), "nearest").round().to(labels.dtype)
    best = torch.zeros(reference.size, device=labels.device)
    out = torch.zeros(reference.size, dtype=labels.dtype, device=labels.device)
    for i in range(0, len(values), _AT_ONCE):
        some = values[i : i + _AT_ONCE]
        votes = carry((labels[None] == some[:, None, None, None]).float(), "linear")
        top, at = votes.max(0)
        out = torch.where(top > best, some[at], out)
        best = torch.maximum(best, top)
    return out


def fuse_labels(
    labels: Sequence[Any], *, images: Sequence[Any] | None = None, target: Any = None,
    radius: int = 2,
) -> Any:  # fmt: skip
    """One label volume from several atlases already carried onto one grid.

    Each atlas casts one vote per voxel. With ``target`` and ``images`` (the atlas images on the
    same grid) a vote weighs the squared local correlation of that atlas with the target there.
    Ties go to the lowest label value.
    """
    import torch

    if not labels:
        raise ValueError("labels must hold at least one volume")
    stack = torch.stack(list(labels))
    if (images is None) != (target is None):
        raise ValueError("images and target weigh the votes together; give both or neither")
    weights = [1.0] * len(labels)
    if images is not None:
        if len(images) != len(labels):
            raise ValueError(f"{len(images)} images for {len(labels)} label volumes")
        measure = local_correlation(scaled(target.float()), radius)
        weights = [measure(scaled(image.float()))[0] + 1e-6 for image in images]
    _check_labels(stack, "labels")
    best = torch.zeros(stack.shape[1:], device=stack.device)
    out = torch.zeros(stack.shape[1:], dtype=stack.dtype, device=stack.device)
    for mine in stack:  # only a label that some atlas has at a voxel can win there
        votes = sum((one == mine) * w for one, w in zip(stack, weights, strict=True))
        out = torch.where((votes > best) | ((votes == best) & (mine < out)), mine, out)
        best = torch.maximum(best, votes)
    return out


def label_runs(labels: Any, image: Any) -> tuple[list[tuple[Any, int]], Any]:
    """``(value, count)`` of every label, rising, and the values of ``image`` with each label in one run in that
    order, ascending within it."""
    values, counts = labels.flatten().unique(return_counts=True)
    x, order = image.flatten().double().sort()
    x = x[labels.flatten()[order].sort(stable=True).indices]
    return list(zip(values.tolist(), counts.tolist(), strict=True)), x


def run_median(x: Any, start: int, n: int) -> Any:
    """The median of the ascending run of ``n`` values of ``x`` from ``start``."""
    return (x[start + (n - 1) // 2] + x[start + n // 2]) / 2


def region_statistics(labels: Any, grid: Grid, image: Any = None) -> dict[int, dict[str, float]]:
    """For each label other than 0: ``volume_mm3``, and the ``mean`` and ``median`` of ``image``
    ``(X, Y, Z)`` in it when one is given."""
    import torch

    if tuple(labels.shape) != grid.size:
        raise ValueError(f"labels have shape {tuple(labels.shape)}, their grid {grid.size}")
    if image is not None:
        grid.check(image, "image", one=True)
        if image.device != labels.device:
            raise ValueError(f"image on {image.device} for labels on {labels.device}")
    _check_labels(labels, "labels")
    voxel = float(abs(np.linalg.det(grid.matrix[:3, :3])))
    parts: list[Any] = []
    if image is None:
        values, counts = labels.flatten().unique(return_counts=True)
        rows = list(zip(values.tolist(), counts.tolist(), strict=True))
    else:
        rows, x = label_runs(labels, image)
    start = 0
    for _, n in rows:
        if image is not None:
            parts += [x[start : start + n].mean(), run_median(x, start, n)]
        start += n
    numbers = torch.stack(parts).tolist() if parts else []
    out: dict[int, dict[str, float]] = {}
    for i, (value, n) in enumerate(rows):
        if value == 0:
            continue
        row = {"volume_mm3": n * voxel}
        if image is not None:
            row["mean"], row["median"] = numbers[2 * i], numbers[2 * i + 1]
        out[int(value)] = row
    return out
