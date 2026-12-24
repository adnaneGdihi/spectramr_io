"""The entries of the filter, elementwise and shift ops of ``coverage.TENSOR_OPS``.

``transform:gaussian_filter`` / ``transform:correlate1d`` (``scipy.ndimage`` semantics),
``transform:unary`` (``unary_into``'s ops), ``transform:shift_kspace`` and
``transform:fourier_shift`` (``kernels/shift.rs``). ``dispatch.op`` calls ``entry(x, **kw)`` and,
on CUDA, adds ``frame=(ordinal, stream)``. The host entries run the native kernels; the device
entries run torch's kernels on the caller's stream, never synchronise and never copy to the host.
What each device entry matches the host to is stated on it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import empty_out
from spectramr_io.transform_entries import _SCIPY, _np, _np_out, _staged, extend


def _real(x: Any, op: str) -> None:
    import torch

    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{op} takes float32 or float64, got {x.dtype}")


def gaussian_filter_cpu(
    x: Any, *, sigmas: Sequence[float], truncate: float = 4.0, mode: str = "reflect",
    cval: float = 0.0, threads: int | None = None,
) -> Any:  # fmt: skip
    out = empty_out(x)
    _native.gaussian_filter_into(_np(x), _np_out(out), list(sigmas), truncate, mode, cval, threads)
    return out


def correlate1d_cpu(
    x: Any, *, weights: Sequence[float], axis: int, mode: str = "reflect", cval: float = 0.0,
    threads: int | None = None,
) -> Any:  # fmt: skip
    out = empty_out(x)
    _native.correlate1d_into(_np(x), _np_out(out), list(weights), axis, mode, cval, threads)
    return out


#: Index modes of ``extend`` that one torch pad kernel also computes, for pads shorter than the line.
_TORCH_PAD = {"reflect": "reflect", "edge": "replicate", "wrap": "circular"}


def _pad_lines(lines: Any, before: int, after: int, rule: str, cval: float) -> Any:
    """``extend`` of ``(N, 1, L)`` lines. A pad that fits the line is one torch kernel (two flips
    for ``symmetric``); a longer one, or an empty line, takes ``extend``'s index map."""
    import torch
    import torch.nn.functional as F

    n = lines.shape[-1]
    if rule == "constant":
        return F.pad(lines, (before, after), value=cval)
    if n > max(before, after):
        if rule == "symmetric":
            head, tail = lines[..., :before].flip(-1), lines[..., n - after :].flip(-1)
            return torch.cat((head, lines, tail), dim=-1)
        return F.pad(lines, (before, after), mode=_TORCH_PAD[rule])
    return extend(lines, 2, before, after, rule)


def _correlate_axis(x: Any, w: Any, axis: int, mode: str, cval: float) -> Any:
    """One ``correlate1d`` pass in float64 (scipy accumulates a line in float64), rounded to the
    dtype of ``x`` (scipy writes each pass in the array dtype)."""
    import torch
    import torch.nn.functional as F

    k = int(w.numel())
    before, after = k // 2, k - 1 - k // 2
    rule = _SCIPY.get(mode)
    if rule is None:
        raise ValueError(
            f"mode {mode!r} is not one of ['reflect', 'mirror', 'nearest', 'wrap', 'constant']"
        )
    v = x.to(torch.float64).movedim(axis, -1)
    lines = _pad_lines(v.reshape(-1, 1, v.shape[-1]), before, after, rule, cval)
    y = F.conv1d(lines, w.view(1, 1, k)).reshape(*v.shape[:-1], -1)
    return y.movedim(-1, axis).to(x.dtype).contiguous()


def gaussian_filter_cuda(
    x: Any, *, sigmas: Sequence[float], truncate: float = 4.0, mode: str = "reflect",
    cval: float = 0.0, threads: int | None = None, frame: tuple[int, int],
) -> Any:  # fmt: skip
    """The host's weights (``gaussian_weights``, scipy's), each axis one float64 ``conv1d`` rounded
    to the dtype: float32 within 1 ulp of the host (the float64 sums round identically unless the
    exact value sits within the float64 order difference of a float32 rounding boundary)."""
    import torch

    from spectramr_io.dispatch import require_cuda

    x = require_cuda(x, op="transform:gaussian_filter")
    _real(x, "transform:gaussian_filter")
    if len(sigmas) != x.dim():
        raise ValueError(f"{len(sigmas)} sigmas for {x.dim()} axes")
    out = x
    for axis, s in enumerate(sigmas):
        w = _native.gaussian_weights(float(s), float(truncate))
        if s <= 1e-15:
            continue
        out = _correlate_axis(out, _staged(w, torch.float64, x.device), axis, mode, cval)
    return out if out is not x else x.clone()


def correlate1d_cuda(
    x: Any, *, weights: Sequence[float], axis: int, mode: str = "reflect", cval: float = 0.0,
    threads: int | None = None, frame: tuple[int, int],
) -> Any:  # fmt: skip
    """One float64 ``conv1d`` pass rounded to the dtype: the bound of ``gaussian_filter_cuda``."""
    import torch

    from spectramr_io.dispatch import require_cuda

    x = require_cuda(x, op="transform:correlate1d")
    _real(x, "transform:correlate1d")
    if not -x.dim() <= axis < x.dim():
        raise ValueError(f"axis {axis} out of range for {x.dim()} dims")
    if not weights:
        raise ValueError("correlate1d: no filter weights given")
    w = _staged([float(v) for v in weights], torch.float64, x.device)
    return _correlate_axis(x, w, axis % x.dim(), mode, cval)


def unary_cpu(x: Any, *, op: str, a: float | None = None, b: float | None = None,
              c: float | None = None) -> Any:  # fmt: skip
    out = empty_out(x)
    _native.unary_into(_np(x), _np_out(out), op, a, b, c)
    return out


def unary_cuda(
    x: Any, *, op: str, a: float | None = None, b: float | None = None, c: float | None = None,
    frame: tuple[int, int],
) -> Any:  # fmt: skip
    """Bitwise the host: ``abs``, ``sign`` (``(0 < x) - (x < 0)``), ``scale_offset`` (two kernels,
    never fused), ``clamp``, ``nan_to_num``, ``sqrt`` (IEEE on both). Within 3 ulp (CUDA libdevice
    against libm): ``exp``, ``log1p``, ``expm1``, ``pow``."""
    import torch

    from spectramr_io.dispatch import require_cuda

    x = require_cuda(x, op="transform:unary")
    _real(x, f"unary {op}")
    ops = {
        "abs": lambda: x.abs(),
        "sqrt": lambda: x.sqrt(),
        "sign": lambda: (x > 0).to(x.dtype) - (x < 0).to(x.dtype),
        "exp": lambda: x.exp(),
        "log1p": lambda: x.log1p(),
        "expm1": lambda: x.expm1(),
        "scale_offset": lambda: torch.mul(x, a).add_(0.0 if b is None else b),
        "clamp": lambda: torch.clamp(x, min=a, max=b),
        "pow": lambda: torch.pow(x, a),
        "nan_to_num": lambda: torch.nan_to_num(x, nan=0.0 if a is None else a, posinf=b, neginf=c),
    }
    if op not in ops:
        raise ValueError(f"unknown op {op!r}; one of {', '.join(ops)}")
    if op in ("scale_offset", "pow") and a is None:
        raise ValueError(f"op {op!r} needs a")
    if op == "clamp" and a is None and b is None:
        raise ValueError("At least one of 'min' or 'max' must not be None")
    return ops[op]()


def _planes(x: Any, op: str) -> tuple[int, int, int]:
    import torch

    if x.dtype not in (torch.complex64, torch.complex128):
        raise TypeError(f"{op}: x must be complex64 or complex128, got {x.dtype}")
    if x.dim() < 2 or x.shape[-1] * x.shape[-2] == 0:
        raise ValueError(f"{op}: x needs (..., H, W), got {tuple(x.shape)}")
    h, w = int(x.shape[-2]), int(x.shape[-1])
    return x.numel() // (h * w), h, w


def shift_kspace_cpu(x: Any, *, dy: float, dx: float) -> Any:
    _planes(x, "transform:shift_kspace")
    out = x.detach().clone().contiguous()
    _native.shift_kspace_inplace(_np_out(out), float(dy), float(dx))
    return out


def _freqs(n: int, dtype: Any, device: Any) -> Any:
    """``centred_freqs``: ``(i - n // 2) / n`` in ``dtype``."""
    import torch

    return (torch.arange(n, dtype=dtype, device=device) - float(n // 2)) / float(n)


def shift_kspace_cuda(x: Any, *, dy: float, dx: float, frame: tuple[int, int]) -> Any:
    """The host's float64 ramp built on the device (bitwise up to CUDA's float64 ``cos``/``sin``,
    within 2 ulp of glibc's), rounded to the dtype, times each plane: within 2 ulp of ``|z|``."""
    import torch

    from spectramr_io.dispatch import require_cuda

    x = require_cuda(x, op="transform:shift_kspace")
    _, h, w = _planes(x, "transform:shift_kspace")
    if dy == 0.0 and dx == 0.0:
        return x.clone()
    fy, fx = (_freqs(n, torch.float64, x.device) for n in (h, w))
    phi = (fy[:, None] * float(dy) + fx[None, :] * float(dx)) * (-2.0 * math.pi)
    ramp = torch.complex(phi.cos(), phi.sin()).to(x.dtype)
    return x * ramp


_SHIFT = "transform:fourier_shift"


def _shift_rows(shifts: Any, n: int) -> Any:
    """The ``(n, 2)`` plane shifts, validated: host rows as float pairs, or the real tensor
    without grad as given (each entry places it; a device tensor is never read back)."""
    import torch

    if not isinstance(shifts, torch.Tensor):
        if len(shifts) != n:
            raise ValueError(f"{_SHIFT}: {len(shifts)} shifts for {n} planes")
        return [[float(a), float(b)] for a, b in shifts]
    if shifts.is_complex() or not shifts.is_floating_point():
        raise TypeError(f"{_SHIFT}: shifts must be a real floating tensor, got {shifts.dtype}")
    if shifts.requires_grad:
        raise ValueError(f"{_SHIFT}: the shifts require grad; the op is not differentiable")
    if tuple(shifts.shape) != (n, 2):
        raise ValueError(f"{_SHIFT}: {n} planes take shifts ({n}, 2), got {tuple(shifts.shape)}")
    return shifts


def fourier_shift_cpu(x: Any, *, shifts: Any) -> Any:
    from spectramr_io.dispatch import place_on

    n, _, _ = _planes(x, _SHIFT)
    rows = _shift_rows(shifts, n)
    if not isinstance(rows, list):
        rows = place_on(rows, x, op=_SHIFT, name="shifts").double().tolist()
    out = x.detach().clone().contiguous()
    _native.fourier_shift_inplace(_np_out(out), [(a, b) for a, b in rows])
    return out


def fourier_shift_cuda(x: Any, *, shifts: Any, frame: tuple[int, int]) -> Any:
    """FFT (cuFFT), the host's float32 ramp (phase bitwise, CUDA ``cosf``/``sinf`` within 2 ulp) in
    FFT order, inverse FFT. A roll of the image is a phase on its spectrum and commutes with the
    ramp, so the host's centring shifts cancel and are not made. Allclose to the host: 1e-5 of the
    plane maximum for complex64 (the FFTs' rounding) and 1e-6 for complex128 (the float32 ramp's).
    ``shifts`` may be a tensor on ``x``'s device, which keeps the call free of host syncs; it is
    bitwise the same rows given on the host."""
    import numpy as np
    import torch

    from spectramr_io.dispatch import place_on, require_cuda

    x = require_cuda(x, op=_SHIFT)
    n, h, w = _planes(x, _SHIFT)
    d = _shift_rows(shifts, n)
    if isinstance(d, list):
        d = _staged(d, torch.float32, x.device)
    else:
        d = place_on(d.to(torch.float32), x, op=_SHIFT, name="shifts")
    planes = x.reshape(n, h, w)
    fy, fx = (torch.fft.ifftshift(_freqs(m, torch.float32, x.device)) for m in (h, w))
    phi = (fy[None, :, None] * d[:, 0, None, None] + 0.0) + fx[None, None, :] * d[:, 1, None, None]
    phi = phi * float(np.float32(-2.0 * math.pi))
    ramp = torch.complex(phi.cos(), phi.sin()).to(x.dtype)
    return torch.fft.ifft2(torch.fft.fft2(planes) * ramp).reshape(x.shape)
