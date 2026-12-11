"""The device physics-field degradations (`degrade/cuda/phys`) against `degrade_into` on the host.

Each case states its tolerance on max |device - host| / max |host|: the fields are synthesised
in the host's float32 order, so only libm against CUDA's transcendentals (and float64 partial
sums in a fixed tree order) move a value. Non-finite inputs must land NaN and +-Inf exactly
where the host puts them. Skips without a CUDA device.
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
REG, SEED = "physics_registry", 20261211
VOX = {"voxel_mm": [3.0, 0.9, 1.1]}


def _plane(shape, seed, lo=0.0, hi=1.0):
    return np.random.default_rng(seed).uniform(lo, hi, (1, 1) + shape[2:]).astype(np.float32)


def _inputs(name, shape):
    if name == "fat_map":
        return {"fat_map": _plane(shape, 3)}
    if name == "kappa_map":
        return {"kappa_map": _plane(shape, 4, 0.7, 1.3)}
    if name == "vox":
        return dict(VOX)
    return {}


# (axis, options, inputs kind, theta, relative tolerance)
CASES = [
    ("coil_miscal", {}, None, 0.7, 2e-6),
    ("coil_miscal", {}, None, 0.0, 0.0),
    ("chemical_shift_phase", {}, None, 0.6, 2e-6),
    ("chemical_shift_phase", {"fat_fraction": 0.4}, "fat_map", 0.9, 2e-6),
    ("b1_transmit", {}, None, 0.6, 2e-6),
    ("b1_transmit", {"sequence": "gre", "fa_deg": 30.0, "tr_ms": 20.0}, "vox", 0.8, 2e-6),
    ("b1_transmit", {"sequence": "gre", "fa_deg": 60.0}, "kappa_map", 0.5, 2e-6),
    ("dielectric_b1", {}, "vox", 0.6, 2e-6),
    ("dielectric_b1", {"sequence": "spoiled_gre", "fa_deg": 20.0}, None, 1.0, 2e-6),
]
SHAPES = [(2, 4, 64, 48), (1, 3, 33, 47)]
IDS = [f"{a}-{i}" for i, (a, *_) in enumerate(CASES)]


def _x(shape, dtype, seed=0):
    rng = np.random.default_rng(seed + sum(shape))
    x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return x.astype(np.complex64) if dtype == "complex64" else x.real.astype(np.float32)


def _host(axis, x, theta, opts, inputs):
    out = np.empty_like(x)
    nat.degrade_into(REG, axis, x, out, theta, SEED, options=opts or None, inputs=inputs or None)
    return out


def _dev(axis, x, theta, opts, inputs):
    xt = torch.from_numpy(x).cuda()
    return gpu.degrade(REG, axis, xt, theta, SEED, options=opts, inputs=inputs).cpu().numpy()


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize(("axis", "opts", "kind", "theta", "rtol"), CASES, ids=IDS)
def test_device_matches_host(axis, opts, kind, theta, rtol, shape, dtype) -> None:
    x, inputs = _x(shape, dtype), _inputs(kind, shape)
    ref = _host(axis, x, theta, opts, inputs)
    got = _dev(axis, x, theta, opts, inputs)
    assert got.dtype == ref.dtype
    scale = float(np.abs(ref).max())
    err = float(np.abs(got - ref).max())
    print(f"{axis} {shape} {dtype}: max abs {err:.3e} rel {err / scale:.3e}")
    assert err <= rtol * scale


@GPU
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize(("axis", "opts", "kind", "theta", "rtol"), CASES, ids=IDS)
def test_non_finite_lands_where_the_host_puts_it(axis, opts, kind, theta, rtol, dtype, bad):
    shape = SHAPES[0]
    x, inputs = _x(shape, dtype, seed=5), _inputs(kind, shape)
    f = x.view(np.float32)
    f[0, 1, 7, 3], f[1, 0, 2, 4], f[1, 3, 60, 40] = bad, bad, bad
    ref = _host(axis, x, theta, opts, inputs).view(np.float32)
    got = _dev(axis, x, theta, opts, inputs).view(np.float32)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
    np.testing.assert_array_equal(np.isposinf(got), np.isposinf(ref))
    np.testing.assert_array_equal(np.isneginf(got), np.isneginf(ref))
    fin = np.isfinite(ref)
    if fin.any():
        scale = max(float(np.abs(ref[fin]).max()), 1e-30)
        assert float(np.abs(got[fin] - ref[fin]).max()) <= max(rtol, 1e-7) * scale


@GPU
@pytest.mark.parametrize(("axis", "opts", "kind", "theta", "rtol"), CASES[:6], ids=IDS[:6])
def test_device_call_is_deterministic_and_never_syncs(axis, opts, kind, theta, rtol) -> None:
    shape = SHAPES[0]
    x = torch.from_numpy(_x(shape, "complex64")).cuda()
    inputs = _inputs(kind, shape)
    gpu.degrade(REG, axis, x, theta, SEED, options=opts, inputs=inputs)  # compile, size, stage
    out = torch.empty_like(x)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        a = gpu.degrade(REG, axis, x, theta, SEED, options=opts, inputs=inputs, out=out).clone()
        b = gpu.degrade(REG, axis, x, theta, SEED, options=opts, inputs=inputs)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(a, b)
