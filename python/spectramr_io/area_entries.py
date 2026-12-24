"""The entries of the ``resample:area`` op of ``coverage.TENSOR_OPS``: one adapter per backend.

``F.interpolate(x, size, mode="area")`` of float32 or float64 ``x`` ``(B, C, *spatial)`` with 1, 2
or 3 spatial dims. The owners take ``(N, Z, Y, X)``, so the batch and channel axes fold into ``N``
and a lower rank gets extent-1 leading axes (a reshape, never a Python loop). ``dispatch.op`` calls
``entry(x, **kw)`` and, on CUDA, adds ``frame=(ordinal, stream)``; the device kernel never
synchronises and never copies to the host.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import resolved

OP = "resample:area"


def _fold(x: Any, size: Sequence[int]) -> tuple[Any, int, list[int], list[int]]:
    import torch

    if x.dim() not in (3, 4, 5):
        raise ValueError(
            f"{OP} wants (B, C, *spatial) with 1 to 3 spatial dims, got {tuple(x.shape)}"
        )
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{OP} takes float32 or float64, got {x.dtype}")
    out = [int(n) for n in size]
    if len(out) != x.dim() - 2:
        raise ValueError(f"{OP}: size must hold {x.dim() - 2} values, got {tuple(size)}")
    ins = [int(n) for n in x.shape[2:]]
    if min(ins + out) <= 0:
        raise ValueError(f"{OP}: sizes must be positive, got input {ins}, output {out}")
    lead = [1] * (3 - len(ins))
    return resolved(x.detach().contiguous()), int(x.shape[0] * x.shape[1]), lead + ins, lead + out


def area_cpu(x: Any, *, size: Sequence[int], threads: int | None = None) -> Any:
    import torch

    x, planes, ins, outs = _fold(x, size)
    out = torch.empty((*x.shape[:2], *outs[3 - (x.dim() - 2) :]), dtype=x.dtype)
    _native.area_into(
        x.view(planes, *ins).numpy(), out.view(planes, *outs).numpy(), threads=threads
    )
    return out


def area_cuda(
    x: Any, *, size: Sequence[int], frame: tuple[int, int], threads: int | None = None
) -> Any:
    import torch

    from spectramr_io import gpu

    gpu.init()
    x, planes, ins, outs = _fold(x, size)
    out = torch.empty((*x.shape[:2], *outs[3 - (x.dim() - 2) :]), dtype=x.dtype, device=x.device)
    _native.gpu_area(*frame, x.data_ptr(), out.data_ptr(), str(x.dtype), planes, ins, outs)
    return out
