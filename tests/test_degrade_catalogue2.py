"""Session 8's ops beyond their golden parity (``test_degrade_catalogue.py`` holds that): options
refused as the live owner refuses them, digests of the native realisation at 1 and 4 threads, and
the structure each owner documents.
"""

from __future__ import annotations

import hashlib
from itertools import pairwise

import numpy as np
import pytest
import torch
from _degrade_inputs import with_voxel

native = pytest.importorskip("spectramr_io")
sources = pytest.importorskip("spectramr.data.transforms.sim2rank_sources")
geometry = pytest.importorskip("spectramr.infrastructure.physics.degradations.geometry")

MASTER = 20261205
RNG = np.random.default_rng(81)
X = (RNG.standard_normal((2, 2, 13, 10)) + 1j * RNG.standard_normal((2, 2, 13, 10))).astype(
    np.complex64
)


def degrade(axis, x, theta, threads=None, **kw):
    out = np.empty_like(x)
    native.degrade_into(
        "physics_registry", axis, x, out, theta, MASTER, threads=threads, **with_voxel(axis, kw)
    )
    return out


def owner(axis, x, theta, opts):
    bound = sources.SOURCES["physics_registry"].bind(axis, dict(opts), {})
    geom = geometry.AcquisitionGeometry(mode=geometry.AcquisitionMode.SLICE_2D, voxel_mm=None)
    return bound.run(torch.from_numpy(x), theta, MASTER, geometry=geom, inputs={})


def fft2c(x):
    ax = (-2, -1)
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=ax), norm="ortho"), axes=ax)


#: sha256 of the native output at θ = 0.6 on ``X`` (native draws), any thread count.
DIGESTS = {
    "slice_pve": "85e00a27ec208371896f2d75362204bc1c0861c09ee3bd1e5be255db38d3e0a4",
    "tse_t2_blur": "11f82985c0fb436e65cfb68e61c528e5dcb39d673e4dd2035a739d5a59e3659d",
    "t1_shot_blur": "3336730f241eab1f84a11ae97c465b9e107e76d27c0f83273b4e8c4e962e62ec",
    "flow_voids": "de984f8f4c47319799cbf10cef4a35132452b6f10b156128d9967f6af4c9f69e",
    "gradient_nonlinearity": "4637743ffe6975ca1a32e9d12b45d15160ffa2fb64c3e2609625a3394baad9b9",
    "gradwarp_residual": "c96cded87782d9bfea8348f6ee231ed0716c179a66a04a02c10545e61ec0d5ef",
    "gradient_scaling_drift": "ff973ea9d87111cde33641777a1a4603beb4be279c69d593ca8a60e684d7ae26",
    "imperfect_inversion": "dc903b7b93abe8914c3c1f2203dc6e970faad805e5786fec39d733888e7d06b7",
    "imperfect_fat_sat": "763417b2b58c551396ffe8b7f25c01c094a0301c82adceecc55d6cb3066e0780",
}
QMAPS = {
    "voxel_mm": None,
    "qmaps.t1": RNG.uniform(200.0, 2000.0, (2, 1, 13, 10)).astype(np.float32),
    "qmaps.pd": RNG.uniform(0.0, 3.0, (13, 10)).astype(np.float32),
}
#: What an op needs beyond ``X`` and θ.
EXTRA = {"imperfect_inversion": {"options": {"ti_ms": 600.0}, "inputs": QMAPS}}


@pytest.mark.parametrize("axis", sorted(DIGESTS))
def test_the_native_realisation_is_pinned_at_any_thread_count(axis):
    kw = EXTRA.get(axis, {})
    one = hashlib.sha256(degrade(axis, X, 0.6, threads=1, **kw).tobytes()).hexdigest()
    assert one == hashlib.sha256(degrade(axis, X, 0.6, threads=4, **kw).tobytes()).hexdigest()
    assert one == DIGESTS[axis]


@pytest.mark.parametrize(
    "axis, opts, match",
    [
        ("tse_t2_blur", {"etl": 1}, "etl must be an integer >= 2"),
        ("tse_t2_blur", {"etl": 16.0}, "etl must be an integer >= 2"),
        ("tse_t2_blur", {"esp_ms": 0.0}, "esp_ms must be a positive number, got 0.0"),
        ("tse_t2_blur", {"esp_ms": float("nan")}, "esp_ms must be a positive number"),
        ("tse_t2_blur", {"order": "spiral"}, r"order must be one of \['centric', 'linear'\]"),
        ("t1_shot_blur", {"profile_ti_fa_ignored": 3}, "must be a sequence name, got 3"),
        ("t1_shot_blur", {"t1_ms": -1.0}, "t1_ms must be a positive number, got -1.0"),
        ("t1_shot_blur", {"ti_ms": 0}, "ti_ms must be a positive number, got 0"),
        ("t1_shot_blur", {"tr_ro_ms": "fast"}, "tr_ro_ms must be a positive number, got 'fast'"),
        ("t1_shot_blur", {"fa_deg": 90.0}, r"fa_deg must be in \(0, 90\) degrees, got 90.0"),
        ("t1_shot_blur", {"t1_ms": 1e-3}, "math domain error"),
        ("flow_voids", {"te_ms": 0.0}, "flow_voids: te_ms must be a finite number > 0"),
        ("gradient_nonlinearity", {"severity": 1e-5, "max_severity": 1e-4}, "cannot be combined"),
        ("gradwarp_residual", {"eps_max": -0.5}, "eps_max must be >= 0; got -0.5"),
        ("gradient_scaling_drift", {"n_states": 0}, r"n_states >= 1; got 0.02, 0.5, 0$"),
        ("gradient_scaling_drift", {"static_fraction": 1.5}, "static_fraction in"),
        ("imperfect_fat_sat", {"band_hz": 0.0}, "band_hz must be positive, got 0.0"),
        ("imperfect_fat_sat", {"fat_fraction": 1.5}, r"fat_fraction must be in \[0, 1\], got 1.5"),
        ("gradient_scaling_drift", {"n_states": 20}, r"n_shots must be in \[1, 13\], got 20"),
        (
            "gradient_scaling_drift",
            {"n_states": 2**40},
            r"n_shots must be in \[1, 13\], got 1099511627776",
        ),
    ],
)
def test_options_raise_as_the_owner(axis, opts, match):
    with pytest.raises(ValueError, match=match):
        owner(axis, X, 0.5, opts)
    with pytest.raises(ValueError, match=match):
        degrade(axis, X, 0.5, options=opts)


def test_options_are_checked_before_the_zero_shortcut():
    with pytest.raises(ValueError, match="order must be one of"):
        degrade("t1_shot_blur", X, 0.0, options={"order": "spiral"})
    np.testing.assert_array_equal(degrade("tse_t2_blur", X, 0.0), X)


def test_a_zero_train_over_t2_raises_where_the_owner_divides_by_zero():
    with pytest.raises(ZeroDivisionError):
        owner("tse_t2_blur", X, 0.5, {"max_train_over_t2": 0.0})
    with pytest.raises(ValueError, match="division by zero"):
        degrade("tse_t2_blur", X, 0.5, options={"max_train_over_t2": 0.0})


@pytest.mark.parametrize(
    "axis, opts", [("tse_t2_blur", {}), ("tse_t2_blur", {"order": "centric"}), ("t1_shot_blur", {})]
)
def test_the_line_filters_weight_lines_and_keep_the_centre_line(axis, opts):
    r = fft2c(degrade(axis, X, 0.8, options=opts)) / fft2c(X)
    np.testing.assert_allclose(r.imag, 0.0, atol=1e-4)
    np.testing.assert_allclose(r, np.broadcast_to(r[..., :1], r.shape), atol=1e-4)
    np.testing.assert_allclose(r[:, :, X.shape[2] // 2], 1.0, atol=1e-5)


def test_slice_pve_is_a_readout_gaussian_narrowing_with_theta():
    r = [np.abs(fft2c(degrade("slice_pve", X, t)) / fft2c(X)) for t in (0.3, 0.6)]
    np.testing.assert_allclose(r[0], np.broadcast_to(r[0][:, :, :1], r[0].shape), atol=1e-4)
    np.testing.assert_allclose(r[1], r[0] ** 4, atol=1e-4)
    np.testing.assert_array_equal(degrade("slice_pve", X, 1e-5), X)


def test_options_the_owner_drops_are_refused():
    # _delegate_gradient_nl swallows max_order and sh_coefficients in **kw; native raises.
    owner("gradient_nonlinearity", X, 0.5, {"max_order": 2})
    with pytest.raises(TypeError, match="unexpected keyword"):
        degrade("gradient_nonlinearity", X, 0.5, options={"max_order": 2})


def test_flow_voids_darken_the_vessels_only_and_keep_a_real_image_real():
    xr = np.abs(X)
    ys = [degrade("flow_voids", xr, t) for t in (0.2, 0.5, 1.0)]
    assert all(y.dtype == np.float32 for y in ys)
    gains = [y / xr for y in ys]
    for lo, hi in pairwise(gains):
        assert (hi <= lo + 1e-7).all()
    assert (gains[-1] >= 0).all() and (gains[-1] == 1).any() and (gains[-1] < 0.5).any()


def test_a_static_scale_drift_is_one_state():
    # static_fraction = 1 renders one state: the output is that scaled image, every line alike.
    y = degrade("gradient_scaling_drift", X, 0.7, options={"static_fraction": 1.0, "n_states": 3})
    z = degrade("gradient_scaling_drift", X, 0.7, options={"static_fraction": 1.0, "n_states": 5})
    np.testing.assert_array_equal(y, z)


def test_imperfect_inversion_needs_qmaps_and_ti_as_the_owner():
    with pytest.raises(ValueError, match="requires input qmaps but none was given"):
        degrade("imperfect_inversion", X, 0.5, options={"ti_ms": 600.0})
    with pytest.raises(ValueError, match=r"needs a positive ti_ms \(no default\), got None"):
        degrade("imperfect_inversion", X, 0.5, inputs=QMAPS)
    with pytest.raises(TypeError, match="takes no input"):
        degrade("imperfect_inversion", X, 0.5, inputs={**QMAPS, "qmaps.m0": QMAPS["qmaps.pd"]})


def test_an_ideal_inversion_adds_nothing():
    kw = {"options": {"ti_ms": 600.0, "max_inefficiency": 0.0}, "inputs": QMAPS}
    np.testing.assert_array_equal(degrade("imperfect_inversion", X, 0.9, **kw), X)


def test_an_inversion_sample_does_not_depend_on_the_batch():
    # tests_ops.rs cannot pass qmaps; this and the 1-vs-4-thread digest cover the op here.
    kw = {"options": {"ti_ms": 600.0}}
    t1 = QMAPS["qmaps.t1"]
    full = degrade("imperfect_inversion", X, 0.6, inputs=QMAPS, **kw)
    one = degrade("imperfect_inversion", X[1:], 0.6, inputs={**QMAPS, "qmaps.t1": t1[1:]}, **kw)
    np.testing.assert_array_equal(full[1:], one)
