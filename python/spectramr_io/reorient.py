"""``as_closest_canonical`` as a tensor op: reorient a volume to RAS+ on the tensor's device.

``canonical_tensor(x, affine)`` returns ``(y, new_affine, stamp)``.

* ``x`` is a torch tensor (CPU or CUDA) or a numpy array of shape ``(..., X, Y, Z)``: the
  *last* three axes are the spatial ones and every leading axis (batch, channel) is carried
  along. This is torch's layout; ``header.canonical`` takes nibabel's, spatial axes first.
* The orientation (axis permutation and flips) is computed on the host from the 4x4 affine by
  the same code as ``header.canonical``; the data then moves on ``x``'s device. A CUDA tensor
  runs the CUDA gather and never touches the host; a build without CUDA raises for it.
* ``y`` is always a fresh contiguous copy on the same device and dtype (also when ``x`` is
  already RAS+, and also on the CPU, so both backends have one semantics), never a view of ``x``.
  Every dtype whose element is 1, 2, 4, 8 or 16 bytes works; the move is bitwise.
* ``new_affine`` is the float64 ``(4, 4)`` ``as_closest_canonical`` returns, the same on both
  backends. ``stamp`` is the backend that moved the data: ``"cpu"`` or ``"cuda"``.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from math import prod
from typing import Any

import numpy as np

from spectramr_io import _native, dispatch

__all__ = ["c_contiguous", "canonical_shape", "canonical_tensor"]


def _split(shape: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, int, int]]:
    if len(shape) < 3:
        raise ValueError(f"x must be (..., X, Y, Z) with three spatial axes, got shape {shape}")
    return shape[:-3], (shape[-3], shape[-2], shape[-1])


def c_contiguous(x: np.ndarray) -> np.ndarray:
    """``np.ascontiguousarray``, on the native kernel when the last three axes are reversed in
    memory: a file-ordered 3-D volume, or a channel-first stack of them. One thread inside a
    ``DataLoader`` worker, the process's grant otherwise."""
    k = x.ndim - 3
    if x.flags.c_contiguous or k < 0 or x.dtype.hasobject:
        return np.ascontiguousarray(x)
    reversed_ = x.transpose(*range(k), k + 2, k + 1, k)
    if not reversed_.flags.c_contiguous:
        return np.ascontiguousarray(x)
    data = sys.modules.get("torch.utils.data")
    threads = 1 if data is not None and data.get_worker_info() is not None else None
    lead, shape = x.shape[:k], reversed_.shape[k:]
    return _gather(reversed_, x.shape, prod(lead), shape, (2, 1, 0), (False,) * 3, threads)


def _gather(
    src: np.ndarray,
    out_shape: tuple[int, ...],
    lead: int,
    shape: tuple[int, ...],
    perm: Any,
    flips: Any,
    threads: int | None,
) -> np.ndarray:
    """``reorient_cpu`` of the C-contiguous ``(lead, *shape)`` bytes of ``src``."""
    out = np.empty(out_shape, dtype=src.dtype)
    _native.reorient_cpu(
        src.reshape(-1).view(np.uint8), out.reshape(-1).view(np.uint8), src.itemsize, lead,
        shape, perm, flips, threads,
    )  # fmt: skip
    return out


def _numpy(x: np.ndarray, affine: Any) -> tuple[np.ndarray, np.ndarray, str]:
    if x.dtype.hasobject:
        raise TypeError("x must not hold Python objects")
    lead, shape = _split(x.shape)
    perm, flips, new_affine = _native.reorient_plan(affine, shape)
    out_shape = (*lead, *(shape[p] for p in perm))
    out = _gather(np.ascontiguousarray(x), out_shape, prod(lead), shape, perm, flips, None)
    return out, new_affine, "cpu"


def canonical_tensor(x: Any, affine: Any) -> tuple[Any, np.ndarray, str]:
    """``(y, new_affine, stamp)``: ``x`` reoriented to RAS+ on its own device; see the module."""
    if isinstance(x, np.ndarray):
        return _numpy(x, affine)
    import torch

    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor or numpy.ndarray, got {type(x).__name__}")
    if x.requires_grad and torch.is_grad_enabled():
        raise ValueError("reorient is data movement without autograd; detach x or use no_grad")
    lead, shape = _split(tuple(x.shape))
    perm, flips, new_affine = _native.reorient_plan(affine, shape)
    prov: dict = {}
    out = dispatch.op(
        "reorient", x.detach().contiguous(), lead=lead, shape=shape, perm=perm, flips=flips,
        provenance=prov,
    )  # fmt: skip
    return out, new_affine, prov["backends"]["reorient"]


def canonical_shape(shape: Sequence[int], affine: Any) -> tuple[tuple[int, int, int], np.ndarray]:
    """The three spatial extents and the affine that :func:`canonical_tensor` gives, from a header."""
    size = tuple(int(n) for n in shape)
    order, _, new_affine = _native.reorient_plan(affine, size)
    return tuple(size[i] for i in order), new_affine
