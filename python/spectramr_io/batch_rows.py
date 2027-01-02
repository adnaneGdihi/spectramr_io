"""A collated batch taken apart and put together by its items, for a chain whose gates pass some of
them only (:mod:`spectramr_io.gpu_chain`), and the host metadata a stage leaves on one. Nothing here
sends an index to the device or waits for it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from spectramr_io import _native


class UnevenBatchError(NotImplementedError, ValueError):
    """A gate passed some items only and the stage changed their shape or entries. One tensor per
    image cannot hold such a batch: run its items apart (:func:`run_chain_parts`) or on the host."""


def buffer_of(t: Any) -> tuple:
    return t.data_ptr(), t.shape, t.stride(), t.dtype


def rows_of(v: Any, rows: list[int], b: int, made: dict) -> Any:
    """Items ``rows`` of the batch value ``v``; no index is sent to the device. ``made`` keeps
    the tensor of a buffer already taken, so images that share one still do."""
    import torch

    if isinstance(v, Mapping):
        return {k: rows_of(x, rows, b, made) for k, x in v.items()}
    if isinstance(v, torch.Tensor) and v.dim() and v.shape[0] == b:
        if rows == list(range(rows[0], rows[-1] + 1)):
            return v[rows[0] : rows[-1] + 1]
        if buffer_of(v) not in made:
            made[buffer_of(v)] = torch.stack([v[r] for r in rows])
        return made[buffer_of(v)]
    if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == b:
        return v[rows]
    if isinstance(v, (list, tuple)) and len(v) == b:
        return [v[r] for r in rows]
    return v


def merged(name: str, key: str, old: Any, new: Any, rows: list[int], made: dict) -> Any:
    """``old`` with items ``rows`` replaced by ``new``'s."""
    import torch

    if isinstance(old, Mapping):
        if set(old) != set(new):
            raise UnevenBatchError(UNEVEN.format(name, f"fields of {key!r}"))
        return {k: merged(name, f"{key}.{k}", x, new[k], rows, made) for k, x in old.items()}
    at = {r: i for i, r in enumerate(rows)}
    if isinstance(old, (torch.Tensor, np.ndarray)):
        if old.shape[1:] != new.shape[1:] or old.dtype != new.dtype:
            raise UnevenBatchError(UNEVEN.format(name, f"shape or dtype of {key!r}"))
        items = [new[at[r]] if r in at else old[r] for r in range(old.shape[0])]
        if isinstance(old, np.ndarray):
            return np.stack(items)
        pair = (buffer_of(old), buffer_of(new))
        if pair not in made:
            made[pair] = torch.stack(items)
        return made[pair]
    if isinstance(old, (list, tuple)):
        return [new[at[r]] if r in at else v for r, v in enumerate(old)]
    if old != new:
        raise UnevenBatchError(UNEVEN.format(name, f"value of {key!r}"))
    return old


UNEVEN = (
    "{}: a gate passed only some items of the batch, and the stage changed the {}; the items no "
    "longer form one batch"
)


def publish(
    batch: dict[str, Any],
    before: Mapping[str, Any],
    published: list[tuple[list, dict[str, Any]]],
    dev: Any,
) -> dict[str, Any]:
    """The stage's host metadata: images' affines, and its entries collated as the host collate
    does, tensors on the device as the rest of a moved batch. Returns those tensors' host values."""
    import torch

    for column in zip(*(affines for affines, _ in published), strict=True):
        key = column[0][0]
        affine = np.array([a for _, a in column], dtype=np.float64)
        batch[key] = {**batch[key], "affine": as_held(affine, key, before)}
    held = {}
    for key in published[0][1]:
        v = _native.plane_collate([{key: entries[key]} for _, entries in published])[key]
        if isinstance(v, torch.Tensor):
            held[key] = v
            v = v.pin_memory().to(dev, non_blocking=True)
        batch[key] = v
    return held


def as_held(affine: Any, key: str, before: Mapping[str, Any]) -> Any:
    """``affine`` of image ``key`` as an array or a tensor, as the batch's collate made it (a new
    image takes the form of the first)."""
    import torch

    images = (v for v in before.values() if isinstance(v, Mapping) and "affine" in v)
    old = before[key] if key in before else next(images)
    if isinstance(old["affine"], torch.Tensor):
        return torch.as_tensor(affine)
    return np.asarray(affine)
