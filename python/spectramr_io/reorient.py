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

from math import prod
from typing import Any

import numpy as np

from spectramr_io import _native

__all__ = ["canonical_tensor"]


def _split(shape: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, int, int]]:
    if len(shape) < 3:
        raise ValueError(f"x must be (..., X, Y, Z) with three spatial axes, got shape {shape}")
    return shape[:-3], (shape[-3], shape[-2], shape[-1])


def _numpy(x: np.ndarray, affine: Any) -> tuple[np.ndarray, np.ndarray, str]:
    if x.dtype.hasobject:
        raise TypeError("x must not hold Python objects")
    lead, shape = _split(x.shape)
    perm, flips, new_affine = _native.reorient_plan(affine, shape)
    src = np.ascontiguousarray(x)
    out = np.empty((*lead, *(shape[p] for p in perm)), dtype=x.dtype)
    _native.reorient_cpu(
        src.reshape(-1).view(np.uint8), out.reshape(-1).view(np.uint8), x.itemsize, prod(lead),
        shape, perm, flips,
    )  # fmt: skip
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
    kind = x.device.type
    if kind not in ("cpu", "cuda"):
        raise NotImplementedError(f"reorient has no {kind} path; it runs on cpu and cuda")
    lead, shape = _split(tuple(x.shape))
    perm, flips, new_affine = _native.reorient_plan(affine, shape)
    x = x.detach().contiguous()
    out = torch.empty((*lead, *(shape[p] for p in perm)), dtype=x.dtype, device=x.device)
    if kind == "cpu":

        def as_bytes(t: Any) -> np.ndarray:
            return t.reshape(-1).view(torch.uint8).numpy()

        _native.reorient_cpu(
            as_bytes(x), as_bytes(out), x.element_size(), prod(lead), shape, perm, flips
        )  # fmt: skip
        return out, new_affine, "cpu"
    from spectramr_io import gpu

    gpu.init()
    stream = torch.cuda.current_stream(x.device).cuda_stream
    _native.gpu_reorient(
        x.device.index, stream, x.data_ptr(), out.data_ptr(), x.element_size(), prod(lead),
        shape, perm, flips,
    )  # fmt: skip
    return out, new_affine, "cuda"
