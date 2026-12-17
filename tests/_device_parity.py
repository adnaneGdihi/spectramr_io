"""The device-parity comparator and its special lanes, shared by every CUDA parity test.

``assert_bitwise`` compares bytes, NaN bytes included: every op writes the one canonical NaN
(``f32::NAN`` / ``f64::NAN``, ``RT_NAN_F/D`` on the device) at a lane it computes and keeps the
bytes of a lane it only moves, so host and device agree byte for byte. ``seed_specials`` plants
payload NaNs of both signs, a signalling NaN and both infinities into a float input, in place.
"""

from __future__ import annotations

import numpy as np
import torch

_UINT = {2: np.uint16, 4: np.uint32, 8: np.uint64}
# Per float width (2: float16 only): +qNaN with payload, -qNaN with payload, +sNaN, +inf, -inf.
_SPECIAL = {
    2: [0x7E12, 0xFE01, 0x7C01, 0x7C00, 0xFC00],
    4: [0x7FC12345, 0xFFC00001, 0x7F800001, 0x7F800000, 0xFF800000],
    8: [0x7FF8000000012345, 0xFFF8000000000001, 0x7FF0000000000001, 0x7FF0000000000000,
        0xFFF0000000000000],
}  # fmt: skip


def both(fn, *ts, dev_kw=None, **kw):
    """``fn(*ts, **kw)`` on the host and on the device (every tensor moved with ``.cuda()``, plus
    ``dev_kw`` on the device call only); returns ``(device result, host result)``."""
    host = fn(*ts, **kw)
    return fn(*(t.cuda() for t in ts), **kw, **(dev_kw or {})), host


def _np(t) -> np.ndarray:
    if torch.is_tensor(t):
        t = t.detach().cpu()
        if t.is_complex():
            t = torch.view_as_real(t)
        if t.dtype == torch.bfloat16:  # numpy has no bfloat16: compared as its bits
            t = t.view(torch.int16)
        return t.contiguous().numpy()
    a = np.asarray(t)
    return a.view(a.real.dtype).reshape(*a.shape, 2) if np.iscomplexobj(a) else a


def bits(t) -> np.ndarray:
    """The raw bytes of a float, complex or integer array as unsigned integers."""
    a = np.ascontiguousarray(_np(t))
    return a.view(_UINT[a.dtype.itemsize]) if a.dtype.itemsize in _UINT else a.view(np.uint8)


# The canonical NaN bytes per float width (f16, f32, f64): what every op writes for a NaN.
CANON = {2: 0x7E00, 4: 0x7FC00000, 8: 0x7FF8000000000000}


def canonical_nans(t) -> np.ndarray:
    """A copy of float array ``t`` with every NaN written as the canonical one: a torch reference
    for an op that computes its NaNs (x86 torch keeps an operand's payload or writes the negative
    default NaN, the op writes ``f32::NAN``), so NaN positions and every other byte still count."""
    a = np.array(_np(t), copy=True)
    a.view(_UINT[a.dtype.itemsize])[np.isnan(a)] = CANON[a.dtype.itemsize]
    return a


def assert_bitwise(got, want, what: str = "") -> None:
    """``got`` and ``want`` are byte-identical, NaN bytes included."""
    g, w = _np(got), _np(want)
    assert g.dtype == w.dtype and g.shape == w.shape, (what, g.dtype, g.shape, w.dtype, w.shape)
    gb, wb = bits(g), bits(w)
    bad = gb != wb
    if not bad.any():
        return
    both_nan = np.isnan(g) & np.isnan(w) if g.dtype.kind == "f" else np.zeros_like(bad)
    at = np.argwhere(bad)[:4].tolist()
    shown = [(i, hex(int(gb[tuple(i)])), hex(int(wb[tuple(i)]))) for i in at]
    raise AssertionError(
        f"{what}: {int(bad.sum())} of {bad.size} differ, {int((bad & both_nan).sum())} only in "
        f"NaN bytes; first (index, device, host): {shown}"
    )


# Device Gamma (CUDA powf) against the host pow_row: the exhaustive maximum, rounded up.
GAMMA_ULP = 1
# Inverted, x * x^(1 - g): the multiply rounds a power already GAMMA_ULP out (measured 2 ulp).
GAMMA_INVERT_ULP = 2
# DoubleAngleB1 in float32: CUDA's acosf (2026-12-12 ruling) against the host's libm acos rounded
# once, then the division by alpha. Measured 2 ulp over 4,194,304 lanes in the sweep of
# test_stage_cuda_b1_mask.py (P100, flip 7.5 and 60), which prints the maximum.
ACOS_B1_ULP = 2


def ulps(got, want) -> np.ndarray:
    """Float32 ulp distance per lane on the monotone integer line (an infinity is one ulp past the
    largest finite value; -0.0 and +0.0 are one apart, so a sign of zero is not hidden)."""
    g, w = (np.asarray(_np(t), np.float32).view(np.int32).astype(np.int64) for t in (got, want))
    g, w = (np.where(v < 0, -(v & 0x7FFFFFFF) - 1, v) for v in (g, w))
    return np.abs(g - w)


def assert_ulp(got, want, n: int, what: str = "") -> int:
    """NaN positions and bytes exact, every other float32 lane within ``n`` ulp; returns the max."""
    assert_nan_bytes(got, want, what)
    fin = ~np.isnan(_np(want))
    d = ulps(got, want)[fin]
    top = int(d.max()) if d.size else 0
    assert top <= n, f"{what}: {int((d > n).sum())} lanes beyond {n} ulp, max {top}"
    return top


def assert_nan_bytes(got, want, what: str = "") -> None:
    """For a comparison that tolerates rounding elsewhere: NaN positions and NaN bytes match."""
    g, w = _np(got), _np(want)
    gn, wn = np.isnan(g), np.isnan(w)
    assert np.array_equal(gn, wn), f"{what}: NaN positions differ"
    assert np.array_equal(bits(g)[gn], bits(w)[wn]), f"{what}: NaN bytes differ"
    for f in (np.isposinf, np.isneginf):
        assert np.array_equal(f(g), f(w)), f"{what}: infinities differ"


def _lane_finite(a: np.ndarray, pair_axis: int | None) -> np.ndarray:
    """Finite mask where a complex value (a pair along ``pair_axis``) is finite only when both of
    its parts are; per element when ``pair_axis`` is None."""
    m = np.isfinite(a)
    if pair_axis is None:
        return m
    ax = pair_axis % a.ndim
    sh = (*a.shape[:ax], a.shape[ax] // 2, 2, *a.shape[ax + 1 :])
    return np.broadcast_to(m.reshape(sh).all(axis=ax + 1, keepdims=True), sh).reshape(a.shape)


def assert_close(
    got, want, rtol: float, what: str = "", fft_specials: bool = False, pair_axis: int | None = None
) -> None:
    """A tolerant comparison: NaN positions and bytes and infinities exact, finite values within
    ``rtol`` of the finite reference's peak (each part of a complex value).

    ``fft_specials`` is the contract for an output that went through a library FFT, held per
    complex value: the mask of finite values is equal, finite values are within ``rtol`` and
    non-finite values are non-finite, but NaN against +-Inf, and the part of a non-finite value
    that stayed finite, are not held. A special input spreads over its whole line, and which parts
    become NaN (inf times an exact-zero twiddle, inf - inf, a trivial twiddle skipped) depends on
    the FFT's factorisation, which cuFFT and the host FFT do not share. A complex tensor pairs its
    parts itself; a real tensor laid out as interleaved (Re, Im) pairs names that axis in
    ``pair_axis``."""
    complex_in = (torch.is_tensor(want) and want.is_complex()) or np.iscomplexobj(want)
    g, w = _np(got), _np(want)
    if fft_specials:
        axis = -1 if complex_in else pair_axis
        fin = _lane_finite(w, axis)
        assert np.array_equal(_lane_finite(g, axis), fin), f"{what}: finite positions differ"
    else:
        fin = np.isfinite(w)
        assert_nan_bytes(got, want, what)
    if fin.any():
        scale = max(float(np.abs(w[fin]).max()), 1e-30)
        err = float(np.abs(g[fin].astype(np.float64) - w[fin]).max())
        assert err <= rtol * scale, f"{what}: rel {err / scale:.3e} > {rtol:.1e}"


def seed_specials(t, stride: int = 7):
    """Plant the special lanes into float (or complex) ``t`` (a tensor or ndarray) in place, in
    every item (dim 0) at lanes ``stride * k + 3`` (k = 0..4) of its flattened values; returns
    ``t``."""
    if isinstance(t, np.ndarray):
        seed_specials(torch.from_numpy(t), stride)
        return t
    v = torch.view_as_real(t) if t.is_complex() else t
    width = v.element_size()
    if not v.is_floating_point() or width not in _SPECIAL or v.dtype == torch.bfloat16:
        return t
    assert v.is_contiguous(), "seed_specials writes in place: pass a contiguous tensor"
    flat = v.reshape(v.shape[0], -1) if v.dim() > 1 else v.reshape(1, -1)
    n = flat.shape[1]
    ib = {2: torch.int16, 4: torch.int32, 8: torch.int64}[width]
    # Signed integers holding the unsigned bit patterns.
    pats = [p - (1 << 8 * width) if p >= 1 << (8 * width - 1) else p for p in _SPECIAL[width]]
    raw = flat.view(ib)
    for k, p in enumerate(pats):
        at = (stride * k + 3) % max(n, 1)
        raw[:, at] = p
    return t
