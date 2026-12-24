"""Top-k, k-th value and argsort along one dimension of a tensor, on the tensor's device.

``topk``, ``kthvalue`` and ``argsort`` are the ``select:*`` rows of ``coverage.TENSOR_OPS`` and run
through ``dispatch.op``: the device picks the CPU or the CUDA entry, a tensor that requires grad
raises (the ops are not differentiable), a device with no entry raises, and nothing is copied
between host and device.

Tie rule with ``stable=True`` (the default), identical on CPU and CUDA: among equal values the
lower index comes first, for ``largest`` and smallest alike and for ascending and descending
argsort; every NaN is equal to every other NaN and above ``+inf`` (first when largest or
descending, last otherwise); ``-0.0 == 0.0``. ``torch.topk`` and an unstable ``torch.sort`` leave
the order of equal values unspecified, so their indices can differ from this rule on ties while
the values agree. ``stable=False`` asks for no tie order: the CPU entry still returns the rule
above, the CUDA entry calls ``torch.topk`` / ``torch.argsort`` directly (cheaper for ``k << n``).

CPU: the native kernels (``topk_into``, ``kth_value_into``, ``argsort_into``) on a zero-copy view;
float16 and bfloat16 are widened to float32 (order preserving) and ``topk`` values are gathered
from the input's raw 16-bit words, since torch's widening and its CPU bfloat16 gather both change
NaN payloads; a float16 or bfloat16 NaN returned by ``kthvalue`` carries an unspecified payload. CUDA: torch's segmented sort on the caller's stream,
after folding ``-0.0`` onto ``0.0`` in the sort keys only; values are gathered from the input, so a ``-0.0`` comes back as ``-0.0``.
No entry synchronises the host. ``kthvalue`` returns the values only; the sign of a zero result
is unspecified on both backends, as in ``torch.kthvalue``.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from math import prod
from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import resolved

TOPK = "select:topk"
KTH = "select:kthvalue"
ARGSORT = "select:argsort"


def _rows(x: Any, dim: int, op: str) -> tuple[Any, tuple[int, ...]]:
    """``x`` with ``dim`` moved last, as a contiguous ``(rows, n)`` tensor, and the leading shape."""
    import torch

    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{op}: expected a tensor, got {type(x).__name__}")
    if x.dim() == 0:
        raise ValueError(f"{op}: a 0-d tensor has no dimension to select along")
    moved = x.movedim(dim, -1)
    lead = tuple(moved.shape[:-1])
    return moved.reshape(prod(lead), moved.shape[-1]).contiguous(), lead


def _back(t: Any, lead: tuple[int, ...], dim: int) -> Any:
    return t.reshape(*lead, t.shape[-1]).movedim(-1, dim)


def _check_k(op: str, k: int, n: int, *, low: int) -> None:
    if not low <= k <= n:
        raise ValueError(f"{op}: k = {k} out of range [{low}, {n}] for a dimension of size {n}")


def topk(
    x: Any,
    k: int,
    dim: int = -1,
    *,
    largest: bool = True,
    stable: bool = True,
    provenance: MutableMapping[str, Any] | None = None,
) -> tuple[Any, Any]:
    """``torch.topk(x, k, dim, largest, sorted=True)`` as ``(values, indices)``, ties by index."""
    from spectramr_io import dispatch

    x2, lead = _rows(x, dim, TOPK)
    _check_k(TOPK, k, x2.shape[1], low=0)
    v, i = dispatch.op(TOPK, x2, k=k, largest=largest, stable=stable, provenance=provenance)
    return _back(v, lead, dim), _back(i, lead, dim)


def kthvalue(
    x: Any,
    k: int,
    dim: int = -1,
    *,
    keepdim: bool = False,
    provenance: MutableMapping[str, Any] | None = None,
) -> Any:
    """``torch.kthvalue(x, k, dim, keepdim).values`` (k 1-based; NaN is the largest value)."""
    from spectramr_io import dispatch

    x2, lead = _rows(x, dim, KTH)
    _check_k(KTH, k, x2.shape[1], low=1)
    out = _back(dispatch.op(KTH, x2, k=k, provenance=provenance)[:, None], lead, dim)
    return out if keepdim else out.squeeze(dim)


def argsort(
    x: Any,
    dim: int = -1,
    *,
    descending: bool = False,
    stable: bool = True,
    provenance: MutableMapping[str, Any] | None = None,
) -> Any:
    """``torch.argsort(x, dim, descending, stable)``; with ``stable`` equal values keep index order."""
    from spectramr_io import dispatch

    x2, lead = _rows(x, dim, ARGSORT)
    out = dispatch.op(ARGSORT, x2, descending=descending, stable=stable, provenance=provenance)
    return _back(out, lead, dim)


def _widen(x: Any) -> Any:
    import torch

    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def topk_cpu(x: Any, *, k: int, largest: bool, stable: bool) -> tuple[Any, Any]:
    import torch

    del stable  # the native kernel always orders ties by index
    x = resolved(x)
    xw = _widen(x)
    rows = x.shape[0]
    v = torch.empty((rows, k), dtype=xw.dtype)
    i = torch.empty((rows, k), dtype=torch.int64)
    if rows and k:
        _native.topk_into(xw.numpy(), v.numpy(), i.numpy(), largest=largest, rows=rows)
    if xw is x:
        return v, i
    # Gather the raw words: torch's half->float widening and its CPU bfloat16 gather both rewrite
    # NaN payloads (0x7FC0 -> 0xFFFF), so the values would not be the input's elements.
    return torch.gather(x.view(torch.int16), 1, i).view(x.dtype), i


def kth_cpu(x: Any, *, k: int) -> Any:
    import torch

    xw = _widen(resolved(x))
    out = torch.empty(x.shape[0], dtype=xw.dtype)
    if x.shape[0]:
        _native.kth_value_into(xw.numpy(), out.numpy(), k)
    return out.to(x.dtype)


def argsort_cpu(x: Any, *, descending: bool, stable: bool) -> Any:
    import torch

    del stable
    out = torch.empty(x.shape, dtype=torch.int64)
    if x.numel():
        _native.argsort_into(
            _widen(resolved(x)).numpy(), out.numpy(), rows=x.shape[0], descending=descending
        )
    return out


def _keys(x: Any) -> Any:
    """Sort keys with ``-0.0`` folded onto ``0.0`` (``-0.0 + 0 == +0.0``), so the two zeros tie."""
    return x + 0 if x.is_floating_point() else x


def topk_cuda(
    x: Any, *, k: int, largest: bool, stable: bool, frame: tuple[int, int]
) -> tuple[Any, Any]:
    import torch

    del frame  # torch launches on the current stream, the one ``frame`` names
    if not stable:
        r = torch.topk(x, k, dim=1, largest=largest, sorted=True)
        return r.values, r.indices
    i = torch.sort(_keys(x), dim=1, descending=largest, stable=True).indices[:, :k].contiguous()
    return torch.gather(x, 1, i), i


def kth_cuda(x: Any, *, k: int, frame: tuple[int, int]) -> Any:
    import torch

    del frame
    return torch.kthvalue(x, k, dim=1).values


def argsort_cuda(x: Any, *, descending: bool, stable: bool, frame: tuple[int, int]) -> Any:
    import torch

    del frame
    if not stable:
        return torch.argsort(x, dim=1, descending=descending)
    return torch.sort(_keys(x), dim=1, descending=descending, stable=True).indices
