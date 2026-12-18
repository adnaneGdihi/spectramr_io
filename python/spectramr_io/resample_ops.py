"""The ``resample:*`` ops of ``coverage.TENSOR_OPS`` on their host owners (CPU tensors).

Each adapter hands a CPU torch tensor to the Rust owner as a zero-copy numpy view and returns a
new tensor; there is no new kernel. The owners take a fixed leading layout, so the batch is folded
by a reshape (never a Python loop over items). Each ``*_cuda`` function is the CUDA entry of its
op: ``resample_grid_cuda`` runs the Resample stage's kernels, the other two the ``interp.cu``
kernels, each on the caller's tensors and stream, bitwise the host owner.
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


def _interp_plan(x: Any, size: Sequence[int]) -> tuple:
    """``(Ho, Wo)`` of a checked ``resample:interpolate`` call on ``x`` ``(B, C, H, W)``."""
    if x.ndim != 4:
        raise ValueError(f"resample:interpolate wants (B, C, H, W), got {tuple(x.shape)}")
    if len(size) != 2:
        raise ValueError(f"resample:interpolate: size must be (Ho, Wo), got {tuple(size)}")
    ho, wo = int(size[0]), int(size[1])
    h, w = x.shape[2:]
    if min(h, w, ho, wo) <= 0:
        raise ValueError(
            f"resample:interpolate: sizes must be positive, got input ({h}, {w}), output "
            f"({ho}, {wo})"
        )
    return ho, wo


def _mode(mode: str, align_corners: bool | None) -> None:
    if mode in ("nearest", "area") and align_corners is not None:
        raise ValueError("resample:interpolate: align_corners is for bilinear and bicubic only")
    if mode not in (*MODES, "area"):
        raise ValueError(f"resample:interpolate: unknown mode {mode!r}; one of {[*MODES, 'area']}")


def resample_interpolate(
    x: Any,
    *,
    size: Sequence[int],
    mode: str = "bilinear",
    align_corners: bool | None = None,
    threads: int | None = None,
) -> Any:
    """``F.interpolate(x, size, mode, align_corners)`` of x ``(B, C, H, W)``.

    ``bilinear`` (float32/float64) and ``bicubic`` (float32) are the Rust kernels; ``nearest``
    indexes by the owner's taps and moves any dtype. As in torch, ``nearest`` and ``area`` take no
    ``align_corners``. ``area`` is :func:`resample_area` (any device it has a path for).
    """
    import torch

    from spectramr_io import _native

    _mode(mode, align_corners)
    if mode == "area":
        return resample_area(x, size=size, threads=threads)
    x = _host(x, "resample:interpolate")
    ho, wo = _interp_plan(x, size)
    b, c, h, w = x.shape
    if mode == "nearest":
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


#: An element width's integer view: ``nearest`` moves bytes, and bfloat16 has no typestr.
_BYTES = {1: "uint8", 2: "int16", 4: "int32", 8: "int64", 16: "complex128"}


_cuda_deps: tuple | None = None


def _load() -> tuple:
    """The CUDA entries' imports, bound once: torch, the native module, the area entry, the gpu
    module, the two dispatch checks and the dtype -> native dtype name table."""
    global _cuda_deps
    import torch

    from spectramr_io import _native, area_entries, gpu
    from spectramr_io.dispatch import require_cuda, require_no_grad

    names = {
        d: str(d).removeprefix("torch.")
        for d in (
            torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int8,
            torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool,
            torch.complex64, torch.complex128,
        )
    }  # fmt: skip
    _cuda_deps = (torch, _native, area_entries, gpu, require_cuda, require_no_grad, names)
    return _cuda_deps


def resample_interpolate_cuda(
    x: Any,
    *,
    size: Sequence[int],
    mode: str = "bilinear",
    align_corners: bool | None = None,
    threads: int | None = None,  # a host knob; the device kernels have no thread pool
    frame: tuple[int, int],
) -> Any:
    """``resample_interpolate`` of a CUDA ``x`` on ``frame``'s stream, bitwise the host owner
    (``runtime/interp.cuh``); ``area`` is ``area_entries.area_cuda``."""
    torch, _native, area_entries, gpu, require_cuda, require_no_grad, names = _cuda_deps or _load()
    _mode(mode, align_corners)
    require_no_grad(x, op="resample:interpolate")
    x = require_cuda(x, op="resample:interpolate")
    if mode == "area":
        return area_entries.area_cuda(x, size=size, frame=frame)
    ho, wo = _interp_plan(x, size)
    gpu.init()
    out = torch.empty((*x.shape[:2], ho, wo), dtype=x.dtype, device=x.device)
    xv, ov = x, out
    name = names.get(x.dtype) or str(x.dtype).removeprefix("torch.")
    if mode == "nearest":
        name = "float64" if x.dtype == torch.float64 else _BYTES[x.element_size()]
        xv, ov = x.view(getattr(torch, name)), out.view(getattr(torch, name))
    _native.gpu_interpolate(
        *frame, xv, ov, list(x.shape), [ho, wo], mode, name, bool(align_corners)
    )
    return out


def resample_interpolate_torch(
    x: Any,
    *,
    size: Sequence[int],
    mode: str = "bilinear",
    align_corners: bool | None = None,
    threads: int | None = None,  # a host knob; torch picks its own parallelism
    frame: tuple[int, int],
) -> Any:
    """``resample_interpolate`` of a CUDA ``x`` through torch's own kernels on the caller's stream:
    ``F.interpolate`` for bilinear and bicubic, the owner's taps through ``index_select`` for
    ``nearest`` (any dtype, bitwise the host). Same checks and refusals as the host op; bilinear and
    bicubic are torch-CUDA's values, not bitwise the host's (the ``interp.cu`` kernels were that)."""
    import torch
    import torch.nn.functional as F

    from spectramr_io import _native, area_entries
    from spectramr_io.dispatch import require_cuda, require_no_grad

    _mode(mode, align_corners)
    require_no_grad(x, op="resample:interpolate")
    x = require_cuda(x, op="resample:interpolate")
    if mode == "area":
        return area_entries.area_cuda(x, size=size, frame=frame)
    ho, wo = _interp_plan(x, size)
    if mode == "bilinear" and x.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"resample:interpolate bilinear takes float32 or float64, got {x.dtype}")
    if mode == "bicubic" and x.dtype != torch.float32:
        raise TypeError(f"resample:interpolate bicubic takes float32, got {x.dtype}")
    if mode == "nearest":
        h, w = x.shape[2:]
        small, dbl = ho + wo <= 128, x.dtype == torch.float64
        ty = _native.interpolate_nearest_taps(h, ho, small, dbl)
        tx = _native.interpolate_nearest_taps(w, wo, small, dbl)
        # Pinned staging and a non-blocking copy: a pageable upload would sync the host.
        ty, tx = (
            torch.tensor(t, dtype=torch.long).pin_memory().to(x.device, non_blocking=True)
            for t in (ty, tx)
        )
        return x.index_select(2, ty).index_select(3, tx)
    return F.interpolate(x, size=(ho, wo), mode=mode, align_corners=bool(align_corners))


def resample_area(x: Any, *, size: Sequence[int], threads: int | None = None) -> Any:
    """``F.interpolate(x, size, mode="area")`` of float32 or float64 ``x`` ``(B, C, *spatial)``,
    1 to 3 spatial dims; the tensor's device picks the backend (``resample:area``)."""
    from spectramr_io import dispatch

    return dispatch.op("resample:area", x, size=tuple(size), threads=threads)


def resample_grid_sample_torch(
    x: Any,
    grid: Any,
    *,
    padding_mode: str = "zeros",
    align_corners: bool = False,
    threads: int | None = None,  # a host knob; torch picks its own parallelism
    frame: tuple[int, int],
) -> Any:
    """``resample_grid_sample`` of CUDA ``x`` and ``grid`` through ``F.grid_sample`` on the caller's
    stream. Same checks and refusals as the host op; the values are torch-CUDA's, not bitwise the
    host's (the ``interp.cu`` kernels were that)."""
    import torch
    import torch.nn.functional as F

    from spectramr_io.dispatch import require_cuda, require_no_grad

    op = "resample:grid_sample"
    require_no_grad(x, grid, op=op)
    x, grid = require_cuda(x, op=op), require_cuda(grid, op=op)
    _gs_check(x, grid)
    if padding_mode not in ("zeros", "border"):
        raise ValueError(f"{op}: padding_mode must be 'zeros' or 'border', got {padding_mode!r}")
    if x.dtype != torch.float32 or grid.dtype != torch.float32:
        raise TypeError(f"{op} takes float32 x and grid, got {x.dtype} and {grid.dtype}")
    return F.grid_sample(x, grid, "bilinear", padding_mode, bool(align_corners))


def _gs_check(x: Any, grid: Any) -> None:
    if x.ndim not in (4, 5) or grid.ndim != x.ndim:
        raise ValueError(
            f"resample:grid_sample wants x (N, C, (D,) H, W) and grid (N, (Do,) Ho, Wo, 2|3); "
            f"got {tuple(x.shape)} and {tuple(grid.shape)}"
        )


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
    _gs_check(x, grid)
    out = torch.empty((x.shape[0], x.shape[1], *grid.shape[1:-1]), dtype=x.dtype)
    _native.grid_sample_into(
        x.numpy(), grid.numpy(), out.numpy(), padding_mode, bool(align_corners), threads
    )
    return out


def resample_grid_sample_cuda(
    x: Any,
    grid: Any,
    *,
    padding_mode: str = "zeros",
    align_corners: bool = False,
    threads: int | None = None,  # a host knob; the device kernels have no thread pool
    frame: tuple[int, int],
) -> Any:
    """``resample_grid_sample`` of CUDA ``x`` and ``grid`` on ``frame``'s stream, bitwise the
    host owner (``gs_eval`` and ``gs_tri`` of ``runtime/interp.cuh``)."""
    torch, _native, _, gpu, require_cuda, require_no_grad, _ = _cuda_deps or _load()
    op = "resample:grid_sample"
    require_no_grad(x, grid, op=op)
    x, grid = require_cuda(x, op=op), require_cuda(grid, op=op)
    _gs_check(x, grid)
    if x.dtype != torch.float32 or grid.dtype != torch.float32:
        raise TypeError(f"{op} takes float32 x and grid, got {x.dtype} and {grid.dtype}")
    gpu.init()
    out = torch.empty((*x.shape[:2], *grid.shape[1:-1]), dtype=x.dtype, device=x.device)
    _native.gpu_grid_sample(
        *frame,
        x,
        grid,
        out,
        list(x.shape),
        list(grid.shape[1:-1]),
        padding_mode,
        bool(align_corners),
    )
    return out
