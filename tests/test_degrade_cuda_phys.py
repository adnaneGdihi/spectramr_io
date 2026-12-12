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


# The ops whose table row reads voxel_mm (it must then be stated; every other op refuses it).
VOX_OPS = {
    "metal_artifact", "flow_voids", "b0_drift", "gradient_scaling_drift", "b1_transmit",
    "dielectric_b1", "imperfect_fat_sat", "imperfect_inversion", "sar_limited_flip",
    "gradwarp_residual",
}


def _inputs(axis, name, shape):
    return ({"voxel_mm": None} if axis in VOX_OPS else {}) | _given(name, shape)


def _given(name, shape):
    if name == "fat_map":
        return {"fat_map": _plane(shape, 3)}
    if name == "kappa_map":
        return {"kappa_map": _plane(shape, 4, 0.7, 1.3)}
    if name == "vox":
        return dict(VOX)
    if name == "fg":
        m = np.zeros((1, 1) + shape[2:], np.float32)
        m[..., 4:-4, 3:-3] = 1.0
        return {"foreground_mask": m}
    if name in ("qmaps", "qmaps_b"):
        lead = (shape[0], 1) if name == "qmaps_b" else (1, 1)
        t1 = np.random.default_rng(5).uniform(200.0, 2000.0, lead + shape[2:]).astype(np.float32)
        return {"qmaps.t1": t1, "qmaps.t2": t1 / 10.0, "qmaps.pd": t1 / 2000.0}
    if name == "ffmap":
        return {"fat_fraction_map": _plane(shape, 7, 0.0, 0.5)}
    if name == "vessels":
        return {"vessel_map": _plane(shape, 8, -0.2, 1.2)}
    if name == "b0":
        return {"b0_map_hz": _plane(shape, 6, -200.0, 200.0)}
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
    ("metal_artifact", {}, "vox", 0.6, 2e-6),
    ("metal_artifact", {"gradient_echo": 1.0, "max_radius_mm": 8.0}, None, 0.9, 2e-6),
    ("metal_artifact", {}, None, 0.0, 0.0),
    ("magic_angle", {}, None, 0.6, 2e-6),
    ("magic_angle", {"collagen_fraction": 0.6}, "fg", 1.0, 2e-6),
    ("magic_angle", {"tissue_class": "brain"}, None, 0.6, 0.0),
    ("field_contrast", {}, "qmaps", 0.7, 2e-6),
    ("field_contrast", {}, "qmaps_b", 0.4, 2e-6),
    ("imperfect_inversion", {"ti_ms": 700.0}, "qmaps", 0.8, 2e-6),
    ("imperfect_inversion", {"ti_ms": 400.0}, "qmaps_b", 0.5, 2e-6),
    ("imperfect_fat_sat", {}, None, 0.7, 2e-6),
    ("imperfect_fat_sat", {"fat_fraction": 0.3}, "fat_map", 0.9, 2e-6),
    ("imperfect_fat_sat", {}, "b0", 0.6, 2e-6),
    ("rician", {}, None, 0.6, 2e-6),
    ("rician", {}, None, 0.0, 0.0),
    ("b0", {}, None, 0.7, 2e-6),
    ("b0", {}, None, 0.0, 0.0),
    ("susceptibility", {}, None, 0.6, 2e-6),
    ("susceptibility", {"b0_axis": "x", "slice_plane": "axial"}, None, 0.9, 2e-6),
    ("b0_drift", {}, "vox", 0.7, 1e-5),
    ("b0_drift", {"sequence": "epi", "esp_s": 5e-4}, "vox", 0.5, 1e-5),
    ("eddy", {}, None, 0.6, 1e-5),
    ("concomitant_phase", {}, None, 0.8, 2e-6),
    ("b0_geometric_distortion", {}, None, 0.6, 2e-6),
    ("b0_geometric_distortion", {"sequence": "epi"}, None, 0.0, 2e-6),
    ("bias", {}, None, 0.7, 2e-6),
    ("sar_limited_flip", {}, None, 0.6, 1e-5),
    ("sar_limited_flip", {"etl": 8, "te_ms": 30.0}, None, 1.0, 1e-5),
    ("chemical_shift", {}, None, 0.6, 1e-5),
    ("chemical_shift", {}, "ffmap", 0.8, 1e-5),
    # The host's sinf is glibc's (under 0.56 ulp, ifunc-chosen per CPU), the device's is correctly
    # rounded; one ulp of grid coordinate moves a random image by about w/2 ulp, hence 1e-5.
    ("geometric_warp", {}, None, 0.6, 1e-5),
    ("geometric_warp", {}, None, 0.0, 0.0),
    ("gradient_nonlinearity", {}, None, 0.7, 2e-6),
    ("flow_ghosts", {}, None, 0.7, 1e-5),
    ("flow_ghosts", {}, "vessels", 0.5, 1e-5),
    ("flow_voids", {}, None, 0.8, 0.0),
    ("flow_voids", {}, "vessels", 0.6, 0.0),
    ("gradwarp_residual", {}, None, 0.7, 2e-6),
    ("gradwarp_residual", {}, "vox", 0.9, 2e-6),
    ("gradwarp_residual", {}, None, 0.0, 0.0),
    ("gradient_scaling_drift", {}, None, 0.7, 1e-5),
    ("gradient_scaling_drift", {"static_fraction": 1.0}, "vox", 0.9, 1e-5),
]
SHAPES = [(2, 4, 64, 48), (1, 3, 33, 47)]
IDS = [f"{a}-{i}" for i, (a, *_) in enumerate(CASES)]


def _x(shape, dtype, seed=0):
    rng = np.random.default_rng(seed + sum(shape))
    x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return x.astype(np.complex64) if dtype == "complex64" else x.real.astype(np.float32)


def _tol(axis, rtol, shape):
    # geometric_warp's grid-coordinate ulp moves the image by about max(H, W) / 2 ulp.
    return rtol * max(1.0, max(shape[-2:]) / 64) if axis == "geometric_warp" else rtol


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
    x, inputs = _x(shape, dtype), _inputs(axis, kind, shape)
    ref = _host(axis, x, theta, opts, inputs)
    got = _dev(axis, x, theta, opts, inputs)
    assert got.dtype == ref.dtype
    scale = float(np.abs(ref).max())
    err = float(np.abs(got - ref).max())
    print(f"{axis} {shape} {dtype}: max abs {err:.3e} rel {err / scale:.3e}")
    assert err <= _tol(axis, rtol, shape) * scale


@GPU
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize(("axis", "opts", "kind", "theta", "rtol"), CASES, ids=IDS)
def test_non_finite_lands_where_the_host_puts_it(axis, opts, kind, theta, rtol, dtype, bad):
    shape = SHAPES[0]
    x, inputs = _x(shape, dtype, seed=5), _inputs(axis, kind, shape)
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


# Per-sample tables grow as B (H + W): a batch and extent past the fixed table region.
LARGE = [(a, o, k, t, r) for i, (a, o, k, t, r) in enumerate(CASES) if t > 0 and CASES[i - 1][0] != a]


@GPU
@pytest.mark.parametrize(("axis", "opts", "kind", "theta", "rtol"), LARGE, ids=[c[0] for c in LARGE])
def test_large_batch_and_extent(axis, opts, kind, theta, rtol) -> None:
    shape = (8, 1, 272, 264)
    x, inputs = _x(shape, "complex64"), _inputs(axis, kind, shape)
    ref = _host(axis, x, theta, opts, inputs)
    got = _dev(axis, x, theta, opts, inputs)
    scale = float(np.abs(ref).max())
    assert float(np.abs(got - ref).max()) <= _tol(axis, max(rtol, 1e-5), shape) * scale


@GPU
@pytest.mark.parametrize(("axis", "opts", "kind", "theta", "rtol"), CASES, ids=IDS)
def test_device_call_is_deterministic_and_never_syncs(axis, opts, kind, theta, rtol) -> None:
    shape = SHAPES[0]
    x = torch.from_numpy(_x(shape, "complex64")).cuda()
    inputs = _inputs(axis, kind, shape)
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


TWIN_FIELDS = [
    ["b0_distortion"], ["gradient_nonlinearity"], ["magic_angle"], ["b1"], ["b0"],
    ["chemical_shift"], ["eddy_current"],
    ["motion", "b0_distortion", "gradient_nonlinearity", "magic_angle", "b1", "b0", "gibbs",
     "chemical_shift", "eddy_current", "spike_noise", "rf_zipper", "noise", "undersampling",
     "rf_crosstalk"],
]  # fmt: skip


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("theta", [0.0, 0.7])
@pytest.mark.parametrize("stages", TWIN_FIELDS, ids=lambda s: "+".join(s[:2]) + f"-{len(s)}")
def test_twin_field_stages_match_host(stages, theta, dtype) -> None:
    x = _x((2, 3, 40, 36), dtype)
    ref = np.empty_like(x)
    nat.degrade_into("twin_native", stages[0], x, ref, theta, SEED, chain=stages[1:] or None)
    xt = torch.from_numpy(x).cuda()
    got = gpu.degrade("twin_native", stages[0], xt, theta, SEED, chain=stages[1:]).cpu().numpy()
    scale = float(np.abs(ref).max())
    err = float(np.abs(got - ref).max())
    print(f"twin {stages} th={theta} {dtype}: max abs {err:.3e} rel {err / scale:.3e}")
    assert err <= 5e-5 * scale


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
def test_b0_subnormal_drop_matches_host(dtype) -> None:
    # strength 28: exp(-112 g / max g) is subnormal for g / max g in (0.78, 0.93), so the
    # device must keep IEEE subnormals (NVRTC -ftz=false) where the host does.
    shape = (2, 3, 64, 48)
    x = _x(shape, dtype)
    ref = _host("b0", x, 0.7, {"strength": 28.0}, {})
    got = _dev("b0", x, 0.7, {"strength": 28.0}, {})
    tiny = np.finfo(np.float32).tiny
    r, g = ref.view(np.float32), got.view(np.float32)
    sub = (r != 0) & (np.abs(r) < tiny)
    assert sub.sum() > 0, "the case no longer reaches the subnormal range"
    assert np.array_equal(r == 0, g == 0)
    assert np.array_equal(sub, (g != 0) & (np.abs(g) < tiny))
    # A complex element is measured against its magnitude: a part near cancellation in the phase
    # product carries sincosf's ulp relative to |z|, not to itself.
    d, m = np.abs(got - ref).ravel(), np.abs(ref).ravel()
    nz = m != 0
    rel = float((d[nz] / m[nz]).max())
    print(f"b0 subnormal {dtype}: {int(sub.sum())} subnormal, max rel {rel:.3e}, "
          f"bits differ at {int((g.view(np.uint32) != r.view(np.uint32)).sum())}")
    # Bound per REPIN.md's b0 row (device exp_f32 against glibc expf at |arg| up to 112).
    assert np.all(d <= 2e-5 * m + 4 * np.float32(2.0**-149))
