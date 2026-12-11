"""The core library's gamma, contrast, bias_field and gaussian_blur on the device against the host.

Tolerances are on max |device - host| / max |host|: bias_field is the host's float32 expression
(bitwise), gamma's power is the CPU's pow_pos ported op for op (bitwise), contrast's mean is a
float64 sum in another order, the blur's taps follow correlate1d's float64 order. Non-finite
inputs must land NaN and +-Inf exactly where the host puts them. Skips without a CUDA device.
"""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
CORE, SEED = "core_library", 20261211

# (axis, theta, pool, rtol); only contrast pools a statistic, and the others refuse `pool`.
CASES = [
    ("gamma", 0.7, None, 0.0),
    ("gamma", 0.0, None, 0.0),
    ("contrast", 0.6, "call", 2e-6),
    ("contrast", 0.9, "sample", 2e-6),
    ("bias_field", 0.8, None, 0.0),
    ("gaussian_blur", 0.3, None, 1e-6),
    ("gaussian_blur", 1.2, None, 1e-6),
]
SHAPES = [(2, 3, 40, 36), (1, 2, 33, 47)]
IDS = [f"{a}-{i}" for i, (a, *_) in enumerate(CASES)]


def _x(shape, dtype, bad=False):
    rng = np.random.default_rng(sum(shape))
    x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    x = x.astype(np.complex64) if dtype == "complex64" else x.real.astype(np.float32)
    if bad:
        x.reshape(-1)[[3, 50, 77]] = [np.nan, np.inf, -np.inf]
    return x


def _host(axis, x, theta, pool):
    out = np.empty_like(x)
    nat.degrade_into(CORE, axis, x, out, theta, SEED, pool=pool)
    return out


def _dev(axis, x, theta, pool):
    xt = torch.from_numpy(x).cuda()
    return gpu.degrade(CORE, axis, xt, theta, SEED, pool=pool).cpu().numpy()


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize(("axis", "theta", "pool", "rtol"), CASES, ids=IDS)
def test_device_matches_host(axis, theta, pool, rtol, shape, dtype) -> None:
    x = _x(shape, dtype)
    ref, got = _host(axis, x, theta, pool), _dev(axis, x, theta, pool)
    assert got.dtype == ref.dtype
    scale = float(np.abs(ref).max())
    err = float(np.abs(got - ref).max())
    print(f"{axis} {shape} {dtype}: max abs {err:.3e} rel {err / scale:.3e}")
    assert err <= rtol * scale


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize(("axis", "theta", "pool", "rtol"), CASES, ids=IDS)
def test_non_finite_positions_match_host(axis, theta, pool, rtol, dtype) -> None:
    x = _x(SHAPES[0], dtype, bad=True)
    r = _host(axis, x, theta, pool).view(np.float32)
    g = _dev(axis, x, theta, pool).view(np.float32)
    for f in (np.isnan, np.isposinf, np.isneginf):
        assert np.array_equal(f(r), f(g)), f.__name__
    ok = np.isfinite(r)
    if ok.any():
        scale = float(np.abs(r[ok]).max())
        assert float(np.abs(g[ok] - r[ok]).max()) <= rtol * scale


@GPU
def test_blur_radius_refusal_matches_host() -> None:
    x = _x((1, 1, 8, 8), "float32")
    with pytest.raises(Exception, match="padding size"):
        _host("gaussian_blur", x, 1.0, None)
    with pytest.raises(Exception, match="padding size"):
        _dev("gaussian_blur", x, 1.0, None)


@GPU
@pytest.mark.parametrize(("axis", "theta", "pool", "rtol"), CASES, ids=IDS)
def test_no_host_sync(axis, theta, pool, rtol) -> None:
    xt = torch.from_numpy(_x(SHAPES[0], "complex64")).cuda()
    gpu.degrade(CORE, axis, xt, theta, SEED, pool=pool)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        gpu.degrade(CORE, axis, xt, theta, SEED, pool=pool)
    finally:
        torch.cuda.set_sync_debug_mode("default")


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("theta", [0.3, 1.0])
def test_gamma_pow_pos_is_bitwise_over_magnitudes(dtype, theta) -> None:
    # Magnitudes from subnormal to 1e30, so ln m and exp cover their whole range reduction.
    rng = np.random.default_rng(11)
    mag = 10.0 ** rng.uniform(-44.0, 30.0, (2, 4, 64, 64))
    x = mag * np.exp(1j * rng.uniform(0, 2 * np.pi, mag.shape))
    x = x.astype(np.complex64) if dtype == "complex64" else (x.real * 0.7).astype(np.float32)
    r = _host("gamma", x, theta, None).view(np.uint32)
    g = _dev("gamma", x, theta, None).view(np.uint32)
    assert np.array_equal(r, g), int((r != g).sum())
