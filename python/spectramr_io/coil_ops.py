"""The per-pixel coil ops with a CPU and a CUDA path: ``unit_coil_rss`` and ``coil_mix``.

``unit_coil_rss(maps, coil_axis, eps)`` is ``maps / sqrt(sum_c |maps|^2 + eps)`` along
``coil_axis``; ``coil_mix(m, x)`` is ``y[p, k] = sum_c m[(p,) k, c] x[p, c]`` along axis 1, ``x``
complex ``(P, C, ...)`` or interleaved real ``(P, 2C, ...)`` and ``m`` complex of ``x``'s precision,
``(K, C)`` or ``(P, K, C)``. The tensors' device picks the backend (``dispatch.op``): the host op
(``unit_coil_rss_into``, ``coil_mix_into``) on CPU, the CUDA kernels on CUDA, enqueued on torch's
current stream without a host sync. Each call returns a new tensor on the input's device; neither
op is differentiable. On finite data the CUDA results equal the host's bit for bit.
"""

from __future__ import annotations

import math
from collections.abc import MutableMapping
from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import resolved

UNIT_RSS = "coils:unit_rss"
MIX = "coils:mix"


def unit_coil_rss(
    maps: Any,
    coil_axis: int = 0,
    eps: float = 1e-8,
    *,
    threads: int | None = None,
    provenance: MutableMapping[str, Any] | None = None,
) -> Any:
    """``maps`` normalised to unit root-sum-of-squares along ``coil_axis``; real or complex."""
    from spectramr_io import dispatch

    return dispatch.op(
        UNIT_RSS, maps, coil_axis=coil_axis, eps=eps, threads=threads, provenance=provenance
    )


def coil_mix(
    m: Any,
    x: Any,
    *,
    threads: int | None = None,
    provenance: MutableMapping[str, Any] | None = None,
) -> Any:
    """``M x`` along axis 1 of ``x``: one ``(K, C)`` matrix, or one per slice ``(P, K, C)``."""
    from spectramr_io import dispatch

    return dispatch.op(MIX, m, x, threads=threads, provenance=provenance)


def _maps_shape(maps: Any, coil_axis: int) -> tuple[int, int, int]:
    _float_or_complex(maps, "maps")
    if not 0 <= coil_axis < maps.dim():
        raise ValueError(f"coil data needs more than {coil_axis} dims, got {tuple(maps.shape)}")
    s = tuple(maps.shape)
    return math.prod(s[:coil_axis]), s[coil_axis], math.prod(s[coil_axis + 1 :])


def _mix_shape(m: Any, x: Any) -> tuple[tuple[int, int, int], int, bool]:
    """``((P, C, post), K, per_slice)``; the dtypes and shapes the host binding requires."""
    import torch

    _float_or_complex(x, "x")
    want = torch.complex128 if x.dtype in (torch.float64, torch.complex128) else torch.complex64
    if m.dtype != want:
        raise TypeError(f"m must be {want} for x of {x.dtype}, got {m.dtype}")
    if x.dim() < 2:
        raise ValueError(f"coil data needs more than 1 dims, got {tuple(x.shape)}")
    ch = x.shape[1]
    if not x.is_complex() and ch % 2:
        raise ValueError(f"interleaved real coil data needs an even channel count, got {ch}")
    c = ch if x.is_complex() else ch // 2
    pre, post = x.shape[0], math.prod(x.shape[2:])
    if m.dim() not in (2, 3) or m.shape[-1] != c or (m.dim() == 3 and m.shape[0] != pre):
        raise ValueError(f"m must be (K, {c}) or ({pre}, K, {c}), got {tuple(m.shape)}")
    return (pre, c, post), m.shape[-2], m.dim() == 3


def _mix_out(x: Any, k: int) -> Any:
    import torch

    rows = k if x.is_complex() else 2 * k
    return torch.empty((x.shape[0], rows, *x.shape[2:]), dtype=x.dtype, device=x.device)


def _float_or_complex(t: Any, name: str) -> None:
    import torch

    if t.dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        raise TypeError(f"{name} must be float32, float64, complex64 or complex128, got {t.dtype}")


def unit_rss_cpu(maps: Any, *, coil_axis: int, eps: float, threads: int | None = None) -> Any:
    import torch

    maps = resolved(maps.contiguous())
    _maps_shape(maps, coil_axis)
    out = torch.empty(maps.shape, dtype=maps.dtype)
    _native.unit_coil_rss_into(maps.numpy(), out.numpy(), coil_axis, eps, threads)
    return out


def unit_rss_cuda(
    maps: Any, *, coil_axis: int, eps: float, frame: tuple[int, int], threads: int | None = None
) -> Any:
    import torch

    from spectramr_io import gpu

    gpu.init()
    maps = resolved(maps.contiguous())
    shape = _maps_shape(maps, coil_axis)
    out = torch.empty(maps.shape, dtype=maps.dtype, device=maps.device)
    _native.gpu_unit_coil_rss(
        *frame, maps.data_ptr(), out.data_ptr(), str(maps.dtype), shape, float(eps)
    )
    return out


def mix_cpu(m: Any, x: Any, *, threads: int | None = None) -> Any:
    m, x = resolved(m.contiguous()), resolved(x.contiguous())
    _, k, _ = _mix_shape(m, x)
    y = _mix_out(x, k)
    _native.coil_mix_into(m.numpy(), x.numpy(), y.numpy(), threads)
    return y


def mix_cuda(m: Any, x: Any, *, frame: tuple[int, int], threads: int | None = None) -> Any:
    from spectramr_io import gpu

    gpu.init()
    m, x = resolved(m.contiguous()), resolved(x.contiguous())
    shape, k, per_slice = _mix_shape(m, x)
    y = _mix_out(x, k)
    _native.gpu_coil_mix(
        *frame, m.data_ptr(), x.data_ptr(), y.data_ptr(), str(x.dtype), per_slice, shape, k
    )
    return y
