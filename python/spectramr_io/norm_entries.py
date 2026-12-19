"""The entries of the ``norm:*`` ops of ``coverage.TENSOR_OPS`` (``kernels/norm``'s vocabulary:
``data/transforms/normalization.py``'s ``normalize_zscore``, ``normalize_minmax``,
``normalize_percentile``, ``normalize_kspace_robust`` and its inverse).

Every entry returns ``(out, stats)``. On the host the statistics are Python floats; on CUDA they
are 0-d device tensors, so nothing waits for the GPU. A host decision that depends on the data
(``zscore`` without ``eps`` at ``std == 0``, ``minmax`` below ``eps``, the NaN repair) is a
``torch.where`` on the device. ``dispatch.op`` adds ``frame=(ordinal, stream)`` on CUDA. The host
entries run the native kernels; the device entries run torch's kernels on the caller's stream.
"""

from __future__ import annotations

from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import empty_out as _out
from spectramr_io.transform_entries import _np, _np_out


def zscore_cpu(x: Any, *, eps: float | None = None, mask: Any = None, threads: int | None = None) -> tuple[Any, dict]:  # fmt: skip
    import torch

    out = _out(x)
    m = (
        None
        if mask is None
        else mask.detach().reshape(x.shape).to(torch.uint8).contiguous().numpy()
    )
    r = _native.zscore_into(_np(x), _np_out(out), eps, m, threads)
    if r is None:  # ZNormalization at std 0: the host leaves out untouched; the entry returns x
        return x.detach().clone(), {"mean": None, "std": None}
    return out, {"mean": r[0], "std": r[1]}


def zscore_cuda(
    x: Any, *, eps: float | None = None, mask: Any = None, threads: int | None = None,
    frame: tuple[int, int],
) -> tuple[Any, dict]:  # fmt: skip
    """Mean and two-pass unbiased std accumulated in float64 (the host's precision, torch's
    order), each rounded to the dtype once: within 1 ulp of the host's; the output then within 8
    eps of its range, the host's own bound against torch. ``std == 0`` without ``eps`` returns
    ``x`` (the host's untouched case) and ``std`` 0."""
    import torch

    from spectramr_io.dispatch import refuse_host_threads, require_cuda

    refuse_host_threads("norm:zscore", threads)
    x = require_cuda(x, op="norm:zscore")
    v = x.reshape(-1).to(torch.float64)
    if mask is None:
        n = float(v.numel())
        mean = v.sum() / n
        ss = ((v - mean) ** 2).sum()
    else:
        keep = mask.reshape(-1) != 0  # a where, not a product: a masked-out NaN stays out
        n = keep.sum().to(torch.float64)
        mean = torch.where(keep, v, 0.0).sum() / n
        ss = torch.where(keep, (v - mean) ** 2, 0.0).sum()
    std = (ss / (n - 1.0)).sqrt().to(x.dtype)
    mean = mean.to(x.dtype)
    if eps is not None:
        std = std + eps
    out = (x - mean) / std
    if eps is None:
        out = torch.where(std == 0, x, out)
    return out, {"mean": mean, "std": std}


def minmax_cpu(x: Any, *, out_range: tuple[float, float] = (0.0, 1.0), eps: float = 1e-8, threads: int | None = None) -> tuple[Any, dict]:  # fmt: skip
    out = _out(x)
    lo, hi, applied = _native.minmax_into(_np(x), _np_out(out), tuple(out_range), eps, threads)
    return out, {"min": lo, "max": hi, "applied": applied}


def minmax_cuda(
    x: Any, *, out_range: tuple[float, float] = (0.0, 1.0), eps: float = 1e-8,
    threads: int | None = None, frame: tuple[int, int],
) -> tuple[Any, dict]:  # fmt: skip
    """Bitwise the host: the same steps, each one rounding in the dtype."""
    import torch

    from spectramr_io.dispatch import refuse_host_threads, require_cuda

    refuse_host_threads("norm:minmax", threads)
    x = require_cuda(x, op="norm:minmax")
    lo, hi = torch.aminmax(x)
    rng = hi - lo
    applied = ~(rng < eps)
    y = ((x - lo) / rng) * (out_range[1] - out_range[0]) + out_range[0]
    return torch.where(applied, y, x), {"min": lo, "max": hi, "applied": applied}


def magnitude(x: Any, pairs: tuple[int, int] | None, eps: float) -> Any:
    """``norm::magnitude`` on the device: complex64 ``|z|`` as the float64 ``sqrt(re^2 + im^2)``
    rounded once (bitwise the host), stacked pairs ``sqrt(re^2 + im^2 + eps)`` in float32 (bitwise),
    else ``|x|``."""
    import torch

    if x.dtype == torch.complex64:
        r = torch.view_as_real(x).reshape(-1, 2).to(torch.float64)
        return (r[:, 0] * r[:, 0] + r[:, 1] * r[:, 1]).sqrt().to(torch.float32)
    if x.dtype != torch.float32:
        raise TypeError(f"the k-space normalisations take float32 or complex64, got {x.dtype}")
    if pairs is None:
        return x.reshape(-1).abs()
    pre, post = pairs
    if x.numel() != 2 * pre * post:
        raise ValueError(f"{x.numel()} values are not ({pre}, 2, {post}) pairs")
    p = x.reshape(pre, 2, post)
    re, im = p[:, 0], p[:, 1]
    return ((re * re + im * im) + eps).sqrt().reshape(-1)


def quantile_scale(m: Any, q: float, floor: float) -> Any:
    """``stats::quantile_scale``: torch's quantile of ``m`` (stride-decimated above 2^24 elements),
    clamped below at ``floor``; the host is bitwise torch's CPU quantile, so this is within 1 ulp."""
    import torch

    big = 1 << 24
    if m.numel() > big:
        m = m[:: -(-m.numel() // big)]
    return torch.clamp(torch.quantile(m, q), min=floor)


def _range_steps(y: Any, out_range: tuple[float, float], clamp: bool, cplx: bool) -> Any:
    lo, hi = out_range
    shifted = lo != 0.0 or hi != 1.0
    if cplx and (shifted or clamp):
        raise NotImplementedError(
            "clamp or out_range on complex data (torch raises or shifts the real part only)"
        )
    if shifted:
        if clamp:
            y = y.clamp(0.0, 1.0)
        return y * (hi - lo) + lo
    return y.clamp(lo, hi) if clamp else y


def _divide(x: Any, scale: Any) -> tuple[Any, bool]:
    """``x / scale``; complex64 as ``re (1/s), im (1/s)`` (torch's complex-by-real kernel)."""
    import torch

    if x.dtype == torch.complex64:
        return torch.view_as_real(x) * (1.0 / scale), True
    return x / scale, False


def percentile_cpu(
    x: Any, *, percentile: float = 0.99, eps: float = 1e-8, out_range: tuple[float, float] = (0.0, 1.0),
    clamp: bool = True, min_scale: float = 0.0, pairs: tuple[int, int] | None = None,
    threads: int | None = None,
) -> tuple[Any, dict]:  # fmt: skip
    out = _out(x)
    s = _native.percentile_into(_np(x), _np_out(out), percentile, eps, tuple(out_range), clamp,
                                min_scale, pairs, threads)  # fmt: skip
    return out, {"scale": s}


def percentile_cuda(
    x: Any, *, percentile: float = 0.99, eps: float = 1e-8, out_range: tuple[float, float] = (0.0, 1.0),
    clamp: bool = True, min_scale: float = 0.0, pairs: tuple[int, int] | None = None,
    threads: int | None = None, frame: tuple[int, int],
) -> tuple[Any, dict]:  # fmt: skip
    """The scale within 1 ulp (``quantile_scale``), then the host's steps bitwise."""
    import torch

    from spectramr_io.dispatch import refuse_host_threads, require_cuda

    refuse_host_threads("norm:percentile", threads)
    x = require_cuda(x, op="norm:percentile")
    scale = quantile_scale(magnitude(x, pairs, eps), percentile, max(eps, min_scale))
    y, cplx = _divide(x, scale)
    y = _range_steps(y, tuple(out_range), clamp, cplx)
    y = torch.where(torch.isnan(y).any(), torch.nan_to_num(y, nan=out_range[0]), y)
    return (torch.view_as_complex(y.contiguous()) if cplx else y), {"scale": scale}


def log_rescale(y: Any, pairs: tuple[int, int], eps: float, ceiling: float | None) -> Any:
    """``map::log_rescale`` of real ``y``: interleaved pairs (``post == 0``, ``|z|`` as float64
    ``sqrt(re^2 + im^2)`` rounded once, glibc ``hypotf``'s value) or stacked ``(pre, 2, post)``
    pairs; each pair times ``f(m) / max(m, eps)``, ``f`` = ``log1p`` or ``expm1(min(m, ceiling))``.
    CUDA ``log1pf`` / ``expm1f`` against libm: within 4 ulp after the products."""
    import torch

    pre, post = pairs
    p = y.reshape(-1, 2, 1) if post == 0 else y.reshape(pre, 2, post)
    re, im = p[:, 0], p[:, 1]
    if post == 0:
        r64, i64 = re.to(torch.float64), im.to(torch.float64)
        m = (r64 * r64 + i64 * i64).sqrt().to(y.dtype)
    else:
        m = ((re * re + im * im) + eps).sqrt()
    f = m.log1p() if ceiling is None else m.clamp(max=ceiling).expm1()
    q = f / m.clamp(min=eps)
    return torch.stack((re * q, im * q), dim=1).reshape(y.shape)


def _pairs_of(x: Any, cplx: bool, *candidates: Any) -> tuple[int, int]:
    if cplx:
        return (0, 0)
    for c in candidates:
        if c is not None:
            return tuple(c)
    return (0, 0)


def kspace_normalize_cpu(
    x: Any, *, percentile: float = 0.99, log_scaling: bool = False, scale: float | None = None,
    pairs: tuple[int, int] | None = None, log_pairs: tuple[int, int] | None = None,
    eps: float = 1e-8, threads: int | None = None,
) -> tuple[Any, dict]:  # fmt: skip
    out = _out(x)
    s = _native.kspace_normalize_into(_np(x), _np_out(out), percentile, log_scaling, scale, pairs,
                                      log_pairs, eps, threads)  # fmt: skip
    return out, {"scale": s}


def kspace_normalize_cuda(
    x: Any, *, percentile: float = 0.99, log_scaling: bool = False, scale: Any = None,
    pairs: tuple[int, int] | None = None, log_pairs: tuple[int, int] | None = None,
    eps: float = 1e-8, threads: int | None = None, frame: tuple[int, int],
) -> tuple[Any, dict]:  # fmt: skip
    """The scale within 1 ulp (or the caller's), the divide bitwise, the log rescale within 4 ulp."""
    import torch

    from spectramr_io.dispatch import refuse_host_threads, require_cuda

    refuse_host_threads("norm:kspace_normalize", threads)
    x = require_cuda(x, op="norm:kspace_normalize")
    if scale is None:
        scale = quantile_scale(magnitude(x, pairs, eps), percentile, eps)
    elif not isinstance(scale, torch.Tensor):
        scale = float(torch.tensor(scale, dtype=torch.float32))  # the host reads an f32 scale
    y, cplx = _divide(x, scale)
    if log_scaling:
        y = log_rescale(y, _pairs_of(x, cplx, log_pairs, pairs), eps, None)
    return (torch.view_as_complex(y.contiguous()) if cplx else y), {"scale": scale}


def kspace_denormalize_cpu(
    x: Any, *, scale: float, log_scaling: bool = False, pairs: tuple[int, int] | None = None,
    eps: float = 1e-8, ceiling: float = 30.0, threads: int | None = None,
) -> tuple[Any, dict]:  # fmt: skip
    out = _out(x)
    _native.kspace_denormalize_into(_np(x), _np_out(out), float(scale), log_scaling, pairs, eps,
                                    ceiling, threads)  # fmt: skip
    return out, {"scale": scale}


def kspace_denormalize_cuda(
    x: Any, *, scale: Any, log_scaling: bool = False, pairs: tuple[int, int] | None = None,
    eps: float = 1e-8, ceiling: float = 30.0, threads: int | None = None, frame: tuple[int, int],
) -> tuple[Any, dict]:  # fmt: skip
    """The log decompression within 4 ulp, the multiply bitwise."""
    import torch

    from spectramr_io.dispatch import refuse_host_threads, require_cuda

    refuse_host_threads("norm:kspace_denormalize", threads)
    x = require_cuda(x, op="norm:kspace_denormalize")
    if x.dtype not in (torch.float32, torch.complex64):
        raise TypeError(f"the k-space normalisations take float32 or complex64, got {x.dtype}")
    cplx = x.dtype == torch.complex64
    y = torch.view_as_real(x) if cplx else x
    if log_scaling:
        y = log_rescale(y, _pairs_of(x, cplx, pairs), eps, ceiling)
    if not isinstance(scale, torch.Tensor):
        scale = float(torch.tensor(scale, dtype=torch.float32))
    y = y * scale
    return (torch.view_as_complex(y.contiguous()) if cplx else y), {"scale": scale}
