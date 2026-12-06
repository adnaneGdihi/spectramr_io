"""Native draws of the k-space and field families: the stream at each op's documented layout, and
nested in θ (one realisation serves every severity)."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
from _degrade_inputs import with_voxel

native = pytest.importorskip("spectramr_native")
MASTER = 20260412
RNG = np.random.default_rng(11)
X = (RNG.standard_normal((3, 2, 12, 10)) + 1j * RNG.standard_normal((3, 2, 12, 10))).astype(
    np.complex64
)
B, C, H, W = X.shape
N = C * H * W


def degrade(source, axis, x, theta, **kw):
    out = np.empty_like(x)
    native.degrade_into(source, axis, x, out, theta, MASTER, **with_voxel(axis, kw))
    return out


def stream(source, axis, kind, n):
    scope = axis if source == "physics_registry" else f"{source}/{axis}"
    out = np.empty(n, np.float32)
    fill = native.stream_fill_normal if kind == "normal" else native.stream_fill_uniform
    fill(MASTER, "degradation_axis", [scope], out, 0)
    return out


def pair(axis):
    flat = stream("physics_registry", axis, "normal", 2 * N * B).reshape(B, 2, N)
    return {"re": flat[:, 0].ravel(), "im": flat[:, 1].ravel()}


def emi_draws(j):
    flat = stream("physics_registry", "emi", "u", 2 * j + B * (H * j + C * j))
    return {"pos": flat[:j], "amp": flat[j : 2 * j], "rows": flat[2 * j :]}


#: axis -> (options, the draws the native call reads, laid out as the module docs state)
LAYOUTS = {
    "resolution_snr": ({}, lambda: pair("resolution_snr")),
    "antialias_rolloff": ({"noise_sigma": 0.2}, lambda: pair("antialias_rolloff")),
    "random_motion": ({}, lambda: {"rand": stream("physics_registry", "random_motion", "u", H)}),
    "stimulated_echo": (
        {},
        lambda: {"rand": stream("physics_registry", "stimulated_echo", "u", 1)},
    ),
    "iq_ghost": ({}, lambda: {"rand": stream("physics_registry", "iq_ghost", "u", 2)}),
    "eddy": ({}, lambda: {"randn": stream("physics_registry", "eddy", "normal", 2 * B)}),
    "coil_miscal": ({}, lambda: {"rand": stream("physics_registry", "coil_miscal", "u", 12 * B)}),
    "emi": ({}, lambda: emi_draws(4)),
    "correlated_coil_noise": ({}, lambda: pair("correlated_coil_noise")),
    "vd_undersamp": ({}, lambda: {"rand": stream("physics_registry", "vd_undersamp", "u", H * W)}),
    "mechanical_vibration": (
        {},
        lambda: {"rand": stream("physics_registry", "mechanical_vibration", "u", 2 * B)},
    ),
    "rigid_motion": (
        {},
        lambda: {"rand": stream("physics_registry", "rigid_motion", "u", B * (2 * H + 8))},
    ),
    "pulsatile_motion": (
        {},
        lambda: {"rand": stream("physics_registry", "pulsatile_motion", "u", 1)},
    ),
    "radial_undersamp": (
        {},
        lambda: {"rand": stream("physics_registry", "radial_undersamp", "u", 1)},
    ),
    "flow_ghosts": ({}, lambda: {"rand": stream("physics_registry", "flow_ghosts", "u", 11 * B)}),
    "b0": ({}, lambda: {"randn": stream("physics_registry", "b0", "normal", 6 * B)}),
}


@pytest.mark.parametrize("axis", sorted(LAYOUTS))
@pytest.mark.parametrize("theta", [0.3, 1.0])
def test_native_draws_are_the_stream_at_the_documented_layout(axis, theta):
    opts, draws = LAYOUTS[axis]
    np.testing.assert_array_equal(
        degrade("physics_registry", axis, X, theta, options=opts),
        degrade("physics_registry", axis, X, theta, options=opts, draws=draws()),
    )


def kspace(y):
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(y, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )


K = kspace(X)
BIG = np.abs(K) > 1e-2 * np.abs(K).max()


@pytest.mark.parametrize(
    "axis", ["translation_drift", "sudden_motion", "random_motion", "mechanical_vibration", "eddy"]
)
def test_line_phase_is_linear_in_theta(axis):
    # r(θ) = K(y) / K(x) is exp(i θ φ): r(2θ) = r(θ)^2 with no phase wrap to resolve.
    r = [kspace(degrade("physics_registry", axis, X, t))[BIG] / K[BIG] for t in (0.25, 0.5, 1.0)]
    assert np.abs(r[0] - 1).max() > 1e-3
    for a, b in pairwise(r):
        np.testing.assert_allclose(a * a, b, atol=2e-4)


def test_coil_miscal_deviation_is_linear_in_theta():
    dev = [
        (degrade("physics_registry", "coil_miscal", X, t) / X - 1).real / t for t in (0.2, 0.5, 1)
    ]
    assert np.abs(dev[0]).max() > 1e-2
    for a, b in pairwise(dev):
        np.testing.assert_allclose(a, b, atol=1e-5)


@pytest.mark.parametrize(
    "source, axis",
    [("physics_registry", "vd_cartesian"), ("core_library", "kspace_undersample")],
)
def test_kept_lines_shrink_with_theta(source, axis):
    kept = [
        (np.abs(kspace(degrade(source, axis, X, t))) > 1e-5 * np.abs(K).max()).any(axis=(0, 1, 3))
        for t in (0.2, 0.5, 0.95)
    ]
    assert (~kept[-1]).any() and all((a >= b).all() for a, b in pairwise(kept))


def test_core_motion_corrupts_nested_lines_with_a_phase_linear_in_theta():
    r = [kspace(degrade("core_library", "motion", X, t)) / K for t in (0.25, 0.5, 1.0)]
    hit = [(np.abs(v - 1) > 1e-4).any(axis=(0, 1, 3)) for v in r]
    assert hit[0].any() and all((a <= b).all() for a, b in pairwise(hit))
    line = hit[0]
    for a, b in pairwise(r):
        np.testing.assert_allclose((a * a)[:, :, line], b[:, :, line], atol=2e-4)


def test_emi_field_is_linear_in_theta():
    add = [(kspace(degrade("physics_registry", "emi", X, t)) - K) / t for t in (0.2, 0.5, 1.0)]
    assert np.abs(add[0]).max() > 1e-2
    for a, b in pairwise(add):
        np.testing.assert_allclose(a, b, atol=1e-4 * np.abs(K).max())


def test_emi_burst_lines_and_values_are_nested_in_theta():
    opts = {"frac_max": 0.6}
    add = [
        (kspace(degrade("physics_registry", "emi_burst", X, t, options=opts)) - K) / t
        for t in (0.3, 0.6, 1.0)
    ]
    hit = [(np.abs(a) > 1e-4 * np.abs(K).max()).any(axis=(1, 3)) for a in add]
    assert hit[0].any() and all((a <= b).all() for a, b in pairwise(hit))
    assert hit[-1].sum() > hit[0].sum()
    for a, b in pairwise(add):
        on = hit[0][:, None, :, None] & np.ones(a.shape, bool)
        np.testing.assert_allclose(a[on], b[on], atol=1e-4 * np.abs(K).max())


def test_radial_kept_cells_grow_as_theta_falls():
    kept = [
        np.abs(kspace(degrade("physics_registry", "radial_undersamp", X, t))) > 1e-5
        for t in (1.0, 0.6, 0.3)
    ]
    assert all((a <= b).all() for a, b in pairwise(kept)) and kept[0].sum() < kept[-1].sum()


@pytest.mark.parametrize("axis", ["flow_ghosts", "rigid_motion"])
def test_ghost_field_or_line_shift_is_linear_in_theta(axis):
    opts = {"max_rotation": 0.0} if axis == "rigid_motion" else {}
    if axis == "flow_ghosts":
        g = [(degrade("physics_registry", axis, X, t) - X) / t for t in (0.3, 0.9)]
        np.testing.assert_allclose(g[0], g[1], atol=1e-5 * np.abs(X).max())
    else:
        r = [
            kspace(degrade("physics_registry", axis, X, t, options=opts)) / kspace(X)
            for t in (0.25, 0.5)
        ]
        np.testing.assert_allclose(r[1], r[0] ** 2, atol=2e-3)
