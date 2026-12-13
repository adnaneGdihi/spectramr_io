"""The ``resample:*`` ops of ``coverage.TENSOR_OPS`` on their host owners (CPU tensors).

Each adapter hands a CPU torch tensor to the Rust owner as a zero-copy numpy view and returns a
new tensor; there is no new kernel. The owners take a fixed leading layout, so the batch is folded
by a reshape (never a Python loop over items). ``resample_grid_cuda`` is the CUDA entry of
``resample:grid`` (the Resample stage's kernels on the caller's tensors); the other two ops have
no CUDA path yet, so a CUDA tensor raises on their ``MISSING_CUDA`` row and in a direct call.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import prod
from typing import Any

MODES = ("bilinear", "bicubic", "nearest")


def _host(t: Any, op: str) -> Any:
    from spectramr_io.dispatch import require_host

    return require_host(t, op)


def resample_grid(
    x: Any,
    *,
    src_grid: Sequence[float],
    dst_grid: Sequence[float],
    interpolation: str = "linear",
    default: float = 0.0,
    chain: Sequence[Sequence[float]] = (),
    threads: int | None = None,
) -> Any:
    """``resample_into`` of ``x`` ``(C, X, Y, Z)`` or ``(B, C, X, Y, Z)`` from ``src_grid`` onto
    ``dst_grid`` (18 floats each, SimpleITK's LPS terms) through the affines of ``chain``."""
    import torch

    from spectramr_io import _native

    x = _host(x, "resample:grid")
    if x.ndim not in (4, 5):
        raise ValueError(
            f"resample:grid wants (C, X, Y, Z) or (B, C, X, Y, Z), got {tuple(x.shape)}"
        )
    size = tuple(int(v) for v in dst_grid[:3])
    out = torch.empty((*x.shape[:-3], *size), dtype=x.dtype)
    # One grid for every item: the batch folds into the owner's channel axis.
    _native.resample_into(
        x.reshape(-1, *x.shape[-3:]).numpy(),
        out.view(-1, *size).numpy(),
        [float(v) for v in src_grid],
        [float(v) for v in dst_grid],
        interpolation,
        float(default),
        chain=[[float(v) for v in a] for a in chain],
        threads=threads,
    )
    return out


def resample_grid_cuda(
    x: Any,
    *,
    src_grid: Sequence[float],
    dst_grid: Sequence[float],
    interpolation: str = "linear",
    default: float = 0.0,
    chain: Sequence[Sequence[float]] = (),
    threads: int | None = None,  # a host knob; the device kernels have no thread pool
    frame: tuple[int, int],
) -> Any:
    """``resample_grid`` of a CUDA ``x`` on ``frame``'s stream: the Resample stage's kernels,
    bitwise the host owner. ``default`` other than +0 and a non-empty ``chain`` raise (the
    kernels have neither); the batch folds into the channel axis as on the host."""
    import torch

    from spectramr_io import _native, gpu
    from spectramr_io.dispatch import require_cuda, require_no_grad

    require_no_grad(x, op="resample:grid")
    x = require_cuda(x, op="resample:grid")
    if x.ndim not in (4, 5):
        raise ValueError(
            f"resample:grid wants (C, X, Y, Z) or (B, C, X, Y, Z), got {tuple(x.shape)}"
        )
    gpu.init()
    size = tuple(int(v) for v in dst_grid[:3])
    out = torch.empty((*x.shape[:-3], *size), dtype=x.dtype, device=x.device)
    xs = (x.numel() // prod(x.shape[-3:]), *x.shape[-3:])
    os = (xs[0], *size)
    args = ([float(v) for v in src_grid], [float(v) for v in dst_grid], interpolation)
    kw = {"default": float(default), "chain": len(chain)}
    dtype = str(x.dtype).removeprefix("torch.")
    need = _native.gpu_resample_grid_workspace(xs, os, *args, dtype, **kw)
    work = torch.empty(need, dtype=torch.uint8, device=x.device)
    _native.gpu_resample_grid(*frame, x, out, xs, os, *args, dtype, work, **kw)
    return out


def resample_interpolate(
    x: Any,
    *,
    size: Sequence[int],
    mode: str = "bilinear",
    align_corners: bool | None = None,
    threads: int | None = None,
) -> Any:
    """``F.interpolate(x, size, mode, align_corners)`` of ``x`` ``(B, C, H, W)``.

    ``bilinear`` (float32/float64) and ``bicubic`` (float32) are the Rust kernels; ``nearest``
    indexes by the owner's taps and moves any dtype. As in torch, ``nearest`` and ``area`` take no
    ``align_corners``. ``area`` is :func:`resample_area` (any device it has a path for).
    """
    import torch

    from spectramr_io import _native

    if mode == "area":
        if align_corners is not None:
            raise ValueError("resample:interpolate: align_corners is for bilinear and bicubic only")
        return resample_area(x, size=size, threads=threads)
    if mode not in MODES:
        raise ValueError(
            f"resample:interpolate: unknown mode {mode!r}; one of {[*MODES, 'area']}"
        )
    x = _host(x, "resample:interpolate")
    if x.ndim != 4:
        raise ValueError(f"resample:interpolate wants (B, C, H, W), got {tuple(x.shape)}")
    if len(size) != 2:
        raise ValueError(f"resample:interpolate: size must be (Ho, Wo), got {tuple(size)}")
    ho, wo = int(size[0]), int(size[1])
    b, c, h, w = x.shape
    if min(h, w, ho, wo) <= 0:
        raise ValueError(
            f"resample:interpolate: sizes must be positive, got input ({h}, {w}), output "
            f"({ho}, {wo})"
        )
    if mode == "nearest":
        if align_corners is not None:
            raise ValueError("resample:interpolate: align_corners is for bilinear and bicubic only")
        small, dbl = ho + wo <= 128, x.dtype == torch.float64
        ty = torch.tensor(_native.interpolate_nearest_taps(h, ho, small, dbl), dtype=torch.long)
        tx = torch.tensor(_native.interpolate_nearest_taps(w, wo, small, dbl), dtype=torch.long)
        return x.index_select(2, ty).index_select(3, tx)
    ac = bool(align_corners)
    out = torch.empty((b, c, ho, wo), dtype=x.dtype)
    if mode == "bilinear":  # the owner is one channel per plane
        _native.interpolate_bilinear_into(
            x.view(b * c, 1, h, w).numpy(), out.view(b * c, 1, ho, wo).numpy(), ac, threads
        )
    else:
        _native.interpolate_bicubic_into(x.numpy(), out.numpy(), ac, threads)
    return out


def resample_area(x: Any, *, size: Sequence[int], threads: int | None = None) -> Any:
    """``F.interpolate(x, size, mode="area")`` of float32 or float64 ``x`` ``(B, C, *spatial)``,
    1 to 3 spatial dims; the tensor's device picks the backend (``resample:area``)."""
    from spectramr_io import dispatch

    return dispatch.op("resample:area", x, size=tuple(size), threads=threads)


def resample_grid_sample(
    x: Any,
    grid: Any,
    *,
    padding_mode: str = "zeros",
    align_corners: bool = False,
    threads: int | None = None,
) -> Any:
    """``F.grid_sample(x, grid, "bilinear", padding_mode, align_corners)`` of float32 ``x``
    ``(N, C, H, W)`` with ``grid`` ``(N, Ho, Wo, 2)``, or ``(N, C, D, H, W)`` with ``grid``
    ``(N, Do, Ho, Wo, 3)`` (trilinear). The owner takes the batch axis itself."""
    import torch

    from spectramr_io import _native

    x, grid = _host(x, "resample:grid_sample"), _host(grid, "resample:grid_sample")
    if x.ndim not in (4, 5) or grid.ndim != x.ndim:
        raise ValueError(
            f"resample:grid_sample wants x (N, C, (D,) H, W) and grid (N, (Do,) Ho, Wo, 2|3); "
            f"got {tuple(x.shape)} and {tuple(grid.shape)}"
        )
    out = torch.empty((x.shape[0], x.shape[1], *grid.shape[1:-1]), dtype=x.dtype)
    _native.grid_sample_into(
        x.numpy(), grid.numpy(), out.numpy(), padding_mode, bool(align_corners), threads
    )
    return out
