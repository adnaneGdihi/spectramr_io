"""The entries of the ``transform:*`` ops of ``coverage.TENSOR_OPS``: one adapter per backend.

``dispatch.op`` calls ``entry(x, **kw)`` and, on CUDA, adds ``frame=(ordinal, stream)``. The host
entries run the native kernels on the tensor's buffer. The device entries never synchronise and
never copy to the host: ``flip`` is the NVRTC reorient gather; the others run torch's kernels on
the caller's stream, with host-computed tables (filter weights, per-plane shifts) staged through
pinned memory. What each device entry matches the host to is stated on it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Number
from typing import Any

from spectramr_io import _native

_INDEX_MODES = ("edge", "reflect", "symmetric", "wrap")
_FILL_MODES = ("constant", "maximum", "minimum", "mean", "median")
#: scipy.ndimage boundary names -> the numpy padding rule each one is (``kernels/conv/boundary.rs``).
_SCIPY = {
    "reflect": "symmetric", "grid-mirror": "symmetric", "mirror": "reflect", "nearest": "edge",
    "wrap": "wrap", "grid-wrap": "wrap", "constant": "constant", "grid-constant": "constant",
}  # fmt: skip


def _np(t: Any) -> Any:
    """The numpy view of a host tensor: bfloat16 (no numpy dtype) as its int16 bits."""
    import torch

    from spectramr_io.dispatch import require_host

    t = require_host(t)
    return (t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy()


def _np_out(t: Any) -> Any:
    """:func:`_np` of an output buffer, which must be C-contiguous: :func:`_np` would hand the
    kernel a contiguous copy, and its writes would never reach ``t``."""
    from spectramr_io.dispatch import require_dense_out

    return _np(require_dense_out(t))


def _bits(t: Any, out: bool = False) -> Any:
    """A movement op's numpy view (:func:`_np_out` when ``out``): bool as uint8 (the bytes are
    what moves)."""
    import torch

    v = t.view(torch.uint8) if t.dtype == torch.bool else t
    return _np_out(v) if out else _np(v)


def _axes(axes: Sequence[int], nd: int, op: str) -> list[int]:
    out = []
    for a in axes:
        if not -nd <= int(a) < nd:
            raise IndexError(f"{op}: axis {a} out of range for {nd} dims")
        out.append(int(a) % nd)
    return out


def _staged(values: Any, dtype: Any, device: Any) -> Any:
    """A host table on ``device`` without a sync: pinned staging, then a non-blocking copy."""
    import torch

    return torch.tensor(values, dtype=dtype).pin_memory().to(device, non_blocking=True)


def flip_cpu(x: Any, *, axes: Sequence[int]) -> Any:
    from spectramr_io.dispatch import empty_out

    out = empty_out(x)
    _native.flip_into(_bits(x), _bits(out, out=True), _axes(axes, x.dim(), "transform:flip"))
    return out


def _runs(shape: Sequence[int], flipped: set[int]) -> list[tuple[int, bool]]:
    """``shape`` with size-1 axes dropped and neighbours of one flip state merged."""
    runs: list[tuple[int, bool]] = []
    for i, n in enumerate(shape):
        f = i in flipped and n > 1
        if n == 1:
            continue
        if runs and runs[-1][1] == f:
            runs[-1] = (runs[-1][0] * n, f)
        else:
            runs.append((n, f))
    return runs


def flip_cuda(x: Any, *, axes: Sequence[int], frame: tuple[int, int]) -> Any:
    """Bitwise ``torch.flip``: merged runs of flipped / kept axes, up to three per gather after a
    leading kept run; a longer alternation flips its first run, then the rest, through one temporary."""
    from spectramr_io import gpu
    from spectramr_io.dispatch import empty_out, require_cuda

    x = require_cuda(x, op="transform:flip")
    ax = _axes(axes, x.dim(), "transform:flip")
    if len(set(ax)) != len(ax):
        raise RuntimeError(f"transform:flip: dims {list(axes)} name an axis twice")
    gpu.init()
    out = empty_out(x)
    runs = _runs(x.shape, set(ax))
    lead = runs.pop(0)[0] if runs and not runs[0][1] else 1
    if not any(f for _, f in runs):
        return out.copy_(x)
    if len(runs) > 3:
        first = next(i for i, (_, f) in enumerate(runs) if f)
        sizes = [n for n, _ in runs]
        head = [lead, *sizes[: first + 1], -1]
        mid = flip_cuda(x.reshape(head), axes=[first + 1], frame=frame).reshape(-1)
        rest = [i + 1 for i, (_, f) in enumerate(runs) if f and i != first]
        return flip_cuda(mid.reshape([lead, *sizes]), axes=rest, frame=frame).reshape(x.shape)
    runs = [(1, False)] * (3 - len(runs)) + runs
    shape, flips = [n for n, _ in runs], [f for _, f in runs]
    _native.gpu_reorient(
        *frame, x.data_ptr(), out.data_ptr(), x.element_size(), lead, shape, [0, 1, 2], flips
    )
    return out


def _crop_check(x: Any, start: Sequence[int], size: Sequence[int]) -> tuple[list[int], list[int]]:
    s, n = [int(v) for v in start], [int(v) for v in size]
    if len(s) != x.dim() or len(n) != x.dim():
        raise ValueError(f"transform:crop: start and size need {x.dim()} values each")
    if any(a < 0 or b < 0 or a + b > d for a, b, d in zip(s, n, x.shape, strict=True)):
        raise ValueError(f"transform:crop: {s} + {n} leaves the shape {tuple(x.shape)}")
    return s, n


def crop_cpu(x: Any, *, start: Sequence[int], size: Sequence[int]) -> Any:
    import torch

    s, n = _crop_check(x, start, size)
    out = torch.empty(n, dtype=x.dtype)
    _native.crop_into(_bits(x), _bits(out, out=True), s)
    return out


def crop_cuda(x: Any, *, start: Sequence[int], size: Sequence[int], frame: tuple[int, int]) -> Any:
    """Bitwise: one strided copy on torch's stream."""
    import torch

    from spectramr_io.dispatch import require_cuda

    x = require_cuda(x, op="transform:crop")
    s, n = _crop_check(x, start, size)
    out = torch.empty(n, dtype=x.dtype, device=x.device)
    return out.copy_(x[tuple(slice(a, a + b) for a, b in zip(s, n, strict=True))])


def _widths(x: Any, widths: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    w = [(int(a), int(b)) for a, b in widths]
    if len(w) != x.dim() or min((v for p in w for v in p), default=0) < 0:
        raise ValueError(f"transform:pad: widths need {x.dim()} non-negative (before, after) pairs")
    return w


def pad_cpu(x: Any, *, widths: Sequence[Sequence[int]], mode: Any = "constant", value: float = 0.0) -> Any:  # fmt: skip
    import torch

    w = _widths(x, _no_bf16(x, widths))
    out = torch.empty([n + a + b for n, (a, b) in zip(x.shape, w, strict=True)], dtype=x.dtype)
    _native.pad_into(_np(x), _np_out(out), w, mode, value)
    return out


def _no_bf16(x: Any, widths: Any) -> Any:
    import torch

    if x.dtype == torch.bfloat16:
        raise TypeError("transform:pad: the owner pads through numpy, which has no bfloat16")
    return widths


def _mode_name(mode: Any, value: float) -> tuple[str, float]:
    """The host's mode parse (``kernels/math/pad.rs::PadMode::parse``) with the same refusals."""
    if isinstance(mode, Number) and not isinstance(mode, bool):
        return "constant", float(mode)
    if callable(mode):
        raise NotImplementedError(
            "a callable padding mode runs Python per call; it is not implemented natively"
        )
    if mode in ("linear_ramp", "empty"):
        raise NotImplementedError(
            f"padding mode {mode!r} is accepted by data/volumes/patching.py but not implemented "
            "natively (linear_ramp follows numpy's version-dependent linspace dtype rules, empty "
            "has no defined content)"
        )
    if mode not in _INDEX_MODES + _FILL_MODES:
        raise KeyError(f'Padding mode "{mode}" not valid')
    return mode, 0.0  # the name "constant" fills numpy's 0, as ``plane::mode_of`` does


def index_map(j: Any, n: int, mode: str) -> Any:
    """Source index of each (shifted) position ``j`` of an ``n``-long axis: ``pad.rs::source_index``."""
    import torch

    if mode == "edge":
        return j.clamp(0, n - 1)
    if mode == "wrap":
        return j.remainder(n)
    if mode == "symmetric":
        r = j.remainder(2 * n)
        return torch.where(r >= n, 2 * n - 1 - r, r)
    if n == 1:
        return torch.zeros_like(j)
    r = j.remainder(2 * (n - 1))
    return torch.where(r >= n, 2 * (n - 1) - r, r)


def extend(x: Any, axis: int, before: int, after: int, mode: str) -> Any:
    """``x`` extended along ``axis`` by an index mode: one ``index_select``, indices built on device."""
    import torch

    n = int(x.shape[axis])
    if n == 0:
        raise ValueError(
            f"can't extend empty axis {axis} using modes other than 'constant' or 'empty'"
        )
    j = torch.arange(-before, n + after, device=x.device)
    return x.index_select(axis, index_map(j, n, mode))


def fill_value(x: Any, mode: str, value: float) -> Any:
    """The fill as the host computes it: a host scalar for a constant, a 0-d device tensor for a
    statistic (``data.max()`` / ``min()``, ``data.float().mean()``, ``torch.quantile(..., 0.5)``)."""
    import torch

    if mode == "constant":
        if x.dtype.is_floating_point or x.dtype.is_complex:
            return value
        if x.dtype == torch.bool:
            return value != 0.0
        info = torch.iinfo(x.dtype)
        if not (math.isfinite(value) and info.min <= math.trunc(value) <= info.max):
            raise ValueError(f"pad constant {value} does not fit {x.dtype}")
        return math.trunc(value)
    if x.dtype.is_complex:
        raise TypeError(f"{mode} padding is not defined for complex data")
    if mode in ("maximum", "minimum"):
        return x.max() if mode == "maximum" else x.min()
    v = x.float()
    s = v.mean() if mode == "mean" else torch.quantile(v, 0.5)
    if x.dtype == torch.bool:
        return s != 0
    return s if x.dtype.is_floating_point else s.trunc()


def pad_cuda(
    x: Any, *, widths: Sequence[Sequence[int]], mode: Any = "constant", value: float = 0.0,
    frame: tuple[int, int],
) -> Any:  # fmt: skip
    """Index modes bitwise the host (pure movement). A constant fill is bitwise; ``maximum`` /
    ``minimum`` / ``median`` are torch's statistic, which the host matches bitwise; ``mean`` is
    torch-CUDA's float32 reduction, within 1 ulp of float32 of the host's float64-accumulated one.
    On integer data a non-finite or out-of-range statistic is undefined here (the host raises; a
    data-dependent raise would sync)."""
    import torch

    from spectramr_io.dispatch import require_cuda

    x = require_cuda(x, op="transform:pad")
    w = _widths(x, _no_bf16(x, widths))
    name, v = _mode_name(mode, value)
    if name in _INDEX_MODES:
        out = x
        for axis, (a, b) in enumerate(w):
            if a or b:
                out = extend(out, axis, a, b, name)
        return out if out is not x else x.clone()
    fill = fill_value(x, name, v)
    out = torch.empty([n + a + b for n, (a, b) in zip(x.shape, w, strict=True)], dtype=x.dtype,
                      device=x.device)  # fmt: skip
    out.fill_(fill)
    out[tuple(slice(a, a + n) for n, (a, _) in zip(x.shape, w, strict=True))] = x
    return out
