"""The per-pixel coil ops with a CPU and a CUDA path: ``unit_coil_rss``, ``coil_mix``,
``sense_combine``.

``unit_coil_rss(maps, coil_axis, eps)`` is ``maps / sqrt(sum_c |maps|^2 + eps)`` along
``coil_axis``; ``coil_mix(m, x)`` is ``y[p, k] = sum_c m[(p,) k, c] x[p, c]`` along axis 1, ``x``
complex ``(P, C, ...)`` or interleaved real ``(P, 2C, ...)`` and ``m`` complex of ``x``'s precision,
``(K, C)`` or ``(P, K, C)``. ``sense_combine(img, maps, coil_axis, min_support_frac)`` is the SENSE
adjoint ``sum_c conj(maps) img`` (``None``) or that over ``sum_c |maps|^2`` floored per plane.
The tensors' device picks the backend (``dispatch.op``): the host op (``unit_coil_rss_into``,
``coil_mix_into``, ``sense_combine_into``) on CPU, the CUDA kernels on CUDA, enqueued on torch's
current stream without a host sync. Each call returns a new tensor on the input's device; no op is
differentiable. On finite data the CUDA results equal the host's bit for bit, except the floored
SENSE ratio, whose divide differs from the host's by a few ulp.
"""

from __future__ import annotations

import math
from collections.abc import MutableMapping
from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import resolved

UNIT_RSS = "coils:unit_rss"
MIX = "coils:mix"
SENSE = "coils:sense_combine"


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


def sense_combine(
    img: Any,
    maps: Any,
    coil_axis: int = 1,
    min_support_frac: float | None = 1e-2,
    *,
    threads: int | None = None,
    provenance: MutableMapping[str, Any] | None = None,
) -> Any:
    """SENSE combine of complex coil images and maps of one shape, ``coil_axis`` removed.

    ``min_support_frac=None`` is the adjoint ``sum_c conj(maps) img``. A number divides it by
    ``sum_c |maps|^2``, clamped below at that fraction of each last-two-axes plane's peak. CUDA
    tensors are complex64 only; complex128 there raises.
    """
    from spectramr_io import dispatch

    return dispatch.op(
        SENSE,
        img,
        maps,
        coil_axis=coil_axis,
        min_support_frac=min_support_frac,
        threads=threads,
        provenance=provenance,
    )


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


def _sense_check(img: Any, maps: Any, coil_axis: int) -> None:
    if not img.is_complex() or maps.dtype != img.dtype:
        raise TypeError(f"img and maps must share a complex dtype, got {img.dtype}, {maps.dtype}")
    if maps.shape != img.shape:
        raise ValueError(f"maps {tuple(maps.shape)} must have img's shape {tuple(img.shape)}")
    if not 0 <= coil_axis < img.dim():
        raise ValueError(f"coil data needs more than {coil_axis} dims, got {tuple(img.shape)}")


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


def sense_cpu(
    img: Any,
    maps: Any,
    *,
    coil_axis: int,
    min_support_frac: float | None,
    threads: int | None = None,
) -> Any:
    import torch

    _sense_check(img, maps, coil_axis)
    img, maps = img.resolve_conj().contiguous(), maps.resolve_conj().contiguous()
    out = torch.empty(img.shape[:coil_axis] + img.shape[coil_axis + 1 :], dtype=img.dtype)
    _native.sense_combine_into(
        img.numpy(), maps.numpy(), out.numpy(), coil_axis, min_support_frac, threads
    )
    return out


def sense_cuda(
    img: Any,
    maps: Any,
    *,
    coil_axis: int,
    min_support_frac: float | None,
    frame: tuple[int, int],
    threads: int | None = None,
) -> Any:
    import torch

    from spectramr_io import gpu

    _sense_check(img, maps, coil_axis)
    if img.dtype != torch.complex64:
        raise TypeError(f"{SENSE}: the CUDA path is complex64 only, got {img.dtype}")
    gpu.init()
    out = torch.empty(
        img.shape[:coil_axis] + img.shape[coil_axis + 1 :], dtype=img.dtype, device=img.device
    )
    # One floor per plane of the last two axes, so the coil axis moves next to them.
    at = max(coil_axis, img.dim() - 3)
    img, maps = (t.resolve_conj().movedim(coil_axis, at).contiguous() for t in (img, maps))
    pre, hw = math.prod(img.shape[:at]), math.prod(img.shape[at + 1 :])
    floor = None
    if min_support_frac is not None:
        # Freed after the enqueue: torch's allocator reuses it in stream order.
        floors = torch.empty(pre, dtype=torch.float32, device=img.device)
        floor = (floors.data_ptr(), float(min_support_frac))
    _native.gpu_sense_combine(
        *frame, img.data_ptr(), maps.data_ptr(), out.data_ptr(), (pre, img.shape[at], hw), floor
    )
    return out
