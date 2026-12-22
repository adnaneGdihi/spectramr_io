"""The coil reductions with a CPU and a CUDA path, beside ``coil_ops``.

``rss(x, axis, keepdim)`` is ``sqrt(sum |x|^2)`` along ``axis``, ``magnitude(x)`` the complex
``abs``, ``mask_covariance(cov, keep)`` ``cov`` with the rows and columns of the
dropped coils zeroed, and ``coil_subset_keep(coils, indices, device)`` the ``(coils,)`` bool keep
set on ``device``. The tensors' device (or ``device``) picks the backend through ``dispatch.op``:
the host kernels on CPU, and on CUDA, for float32 / complex64 only, work enqueued on torch's
current stream without a host sync. None is differentiable.
"""

from __future__ import annotations

import math
from collections.abc import MutableMapping, Sequence
from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import resolved

RSS = "coils:rss"
MAGNITUDE = "coils:magnitude"
MASK_COV = "coils:mask_covariance"
SUBSET_KEEP = "coils:coil_subset_keep"


def rss(
    x: Any,
    axis: int = 0,
    keepdim: bool = True,
    *,
    provenance: MutableMapping[str, Any] | None = None,
) -> Any:
    """``sqrt(sum(|x|^2, axis))`` of real or complex ``x``."""
    from spectramr_io import dispatch

    return dispatch.op(RSS, x, axis=axis, keepdim=keepdim, provenance=provenance)


def magnitude(x: Any, *, provenance: MutableMapping[str, Any] | None = None) -> Any:
    """``x.abs()`` of complex ``x``."""
    from spectramr_io import dispatch

    return dispatch.op(MAGNITUDE, x, provenance=provenance)


def mask_covariance(
    cov: Any, keep: Any, *, provenance: MutableMapping[str, Any] | None = None
) -> Any:
    """``cov`` ``(C, C)`` with the rows and columns of the coils ``keep`` drops zeroed."""
    from spectramr_io import dispatch

    return dispatch.op(MASK_COV, cov, keep, provenance=provenance)


def coil_subset_keep(
    coils: int,
    indices: Sequence[int],
    *,
    device: Any = "cpu",
    provenance: MutableMapping[str, Any] | None = None,
) -> Any:
    """The ``(coils,)`` bool keep set of the fixed ``indices`` on ``device``."""
    from spectramr_io import dispatch

    return dispatch.op(
        SUBSET_KEEP, device=device, coils=coils, indices=indices, provenance=provenance
    )


def _complex(t: Any, name: str) -> None:
    import torch

    if t.dtype not in (torch.complex64, torch.complex128):
        raise TypeError(f"{name} must be complex64 or complex128, got {t.dtype}")


def _single(t: Any, name: str) -> None:
    import torch

    if t.dtype not in (torch.float32, torch.complex64):
        raise NotImplementedError(
            f"{name}: the CUDA entry takes float32 or complex64, got {t.dtype}; it does not copy "
            "to the host or narrow the dtype behind the caller's back"
        )


def _rss_shape(x: Any, axis: int, keepdim: bool) -> tuple[int, tuple[int, ...]]:
    """The non-negative ``axis`` and the result's shape."""
    import torch

    if x.dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        raise TypeError(f"x must be float32, float64, complex64 or complex128, got {x.dtype}")
    if not -x.dim() <= axis < x.dim():
        raise ValueError(f"axis {axis} out of range for {x.dim()} dims")
    axis %= x.dim()
    s = tuple(x.shape)
    return axis, (*s[:axis], *((1,) if keepdim else ()), *s[axis + 1 :])


def rss_cpu(x: Any, *, axis: int, keepdim: bool) -> Any:
    import torch

    x = resolved(x.contiguous())
    axis, shape = _rss_shape(x, axis, keepdim)
    out = torch.empty(shape, dtype=x.real.dtype if x.is_complex() else x.dtype)
    _native.rss_into(x.numpy(), out.numpy(), axis)
    return out


def rss_cuda(x: Any, *, axis: int, keepdim: bool, frame: tuple[int, int]) -> Any:
    import torch

    from spectramr_io import gpu

    gpu.init()
    _single(x, "x")
    x = resolved(x.contiguous())
    axis, shape = _rss_shape(x, axis, keepdim)
    s = tuple(x.shape)
    out = torch.empty(shape, dtype=torch.float32, device=x.device)
    dims = (math.prod(s[:axis]), s[axis], math.prod(s[axis + 1 :]))
    _native.gpu_coil_rss(*frame, x.data_ptr(), out.data_ptr(), x.is_complex(), dims)
    return out


def magnitude_cpu(x: Any) -> Any:
    import torch

    _complex(x, "x")
    x = resolved(x.contiguous())
    out = torch.empty(x.shape, dtype=x.real.dtype)
    _native.complex_abs_into(x.numpy(), out.numpy())
    return out


def magnitude_cuda(x: Any, *, frame: tuple[int, int]) -> Any:
    import torch

    from spectramr_io import gpu

    gpu.init()
    _complex(x, "x")
    _single(x, "x")
    x = resolved(x.contiguous())
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    _native.gpu_coil_magnitude(*frame, x.data_ptr(), out.data_ptr(), x.numel())
    return out


def _covariance(cov: Any, keep: Any) -> None:
    import torch

    _complex(cov, "cov")
    if keep.dtype != torch.bool or keep.dim() != 1 or cov.shape != (keep.numel(),) * 2:
        raise ValueError(
            f"mask_covariance takes cov (C, C) and keep (C,) bool, got {tuple(cov.shape)} and "
            f"{tuple(keep.shape)} {keep.dtype}"
        )


def mask_covariance_cpu(cov: Any, keep: Any) -> Any:
    import torch

    _covariance(cov, keep)
    cov = resolved(cov.contiguous())
    out = torch.empty_like(cov)
    _native.mask_covariance_into(cov.numpy(), keep.contiguous().numpy(), out.numpy())
    return out


def mask_covariance_cuda(cov: Any, keep: Any, *, frame: tuple[int, int]) -> Any:
    """torch's kernels on the caller's stream."""
    _covariance(cov, keep)
    _single(cov, "cov")
    return cov * (keep[:, None] & keep[None, :])


def subset_keep_cpu(*, coils: int, indices: Sequence[int]) -> Any:
    import torch

    keep = torch.zeros(coils, dtype=torch.bool)
    _native.coil_subset_keep_into(keep.numpy(), [int(i) for i in indices])
    return keep


def subset_keep_cuda(*, coils: int, indices: Sequence[int], frame: tuple[int, int]) -> Any:
    """The keep set is host input (python ints): checked and built by the host op, then copied to
    the device."""
    return subset_keep_cpu(coils=coils, indices=indices).to(f"cuda:{frame[0]}")
