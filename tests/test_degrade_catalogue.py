"""The catalogue axes against their owners (``goldens/degrade_catalogue_*_golden.npz``).

Same protocol as ``test_degrade_kspace.py``: the owners' recorded draws (float64 ones kept in
float64) at θ in {0, 0.37, 0.7, 1}, complex, real and non-finite inputs; NaN and inf positions
agree, finite values within ``FFT_RTOL`` of the output's max, bitwise at θ = 0 (the owners
return ``x``). Native draws: the stream at each module's documented layout, nested in θ.
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from _degrade_inputs import VOXEL_AXES, with_voxel

native = pytest.importorskip("spectramr_io")
GOLDENS = Path(__file__).parent / "goldens"
FILES = {
    f: np.load(GOLDENS / f"degrade_catalogue_{f}_golden.npz")
    for f in (
        "motion",
        "fieldwarp",
        "inputs",
        "field",
        "transmit",
        "geometry",
        "sequence",
        "flow2",
        "warp2",
        "prep",
        "fatsat",
        "sar",
        "field2",
        "cs",
    )
}
FFT_RTOL = 1e-6
#: Owners that return ``x`` at θ = 0 (bitwise there); the others run their arithmetic.
IDENTITY_AT_ZERO = {
    "respiratory_motion",
    "local_intermittent_motion",
    "b0_drift",
    "b1_transmit",
    "dielectric_b1",
    "metal_artifact",
    "slice_pve",
    "tse_t2_blur",
    "t1_shot_blur",
    "flow_voids",
    "gradwarp_residual",
    "gradient_scaling_drift",
    "imperfect_inversion",
    "imperfect_fat_sat",
    "sar_limited_flip",
    "field_contrast",
    "cs_recon_artifacts",
}


# The three exceptions to FFT_RTOL, owner decisions pending (README "Session 5").
# The field's FFT-pair error enters the output as the phase 2πθ ΔB0.
SUSCEPTIBILITY_RTOL_PER_PHASE = FFT_RTOL
# The field's float32 mean follows torch's CPU-dispatched summation order; EPI moves it 8x further.
B0_GEOMETRIC_RTOL = 4 * FFT_RTOL
# The field differs by ulps (torch's mode-sum tail order, SLEEF vs libm sin/cos); pixels move by it.
GEOMETRIC_WARP_RTOL = 2 * FFT_RTOL
# New, owner decision pending: the FFT pair plus the echo weights' EPG error (libm against SLEEF in
# every relaxation and mixing factor, bounded to first order in kernels/tests_epg.rs), which scales
# a whole line's spectrum.
SAR_RTOL = 2 * FFT_RTOL


# ISTA's two maps (the data-consistency projection, the Haar soft threshold) are non-expansive,
# so each iteration adds at most one FFT pair's error to what it inherits.
def cs_bound(opts):
    return (opts.get("iterations", 20) + 1) * FFT_RTOL


def field_contrast_bound(opts, inputs, theta, want):
    """Per element: the ratio ``S_t / S_s`` carries each signal's FFT-pair error, which is
    ``FFT_RTOL`` of its plane's peak, so ``FFT_RTOL (max S / S_i)`` relative at voxel ``i``; plus
    ``FFT_RTOL`` of the output's max for the rescale and the multiply."""
    b0, floor = opts.get("b0_T", 3.0), opts.get("floor_field_T", 0.05)
    tr, te = opts.get("tr_ms", 500.0), opts.get("te_ms", 14.0)
    a = np.radians(opts.get("fa_deg", 90.0))
    t1, t2 = (np.asarray(inputs[f"qmaps.{k}"], np.float64) for k in ("t1", "t2"))
    t1, t2 = np.broadcast_arrays(t1, t2)

    def kappa(b):
        r = b / b0
        e1 = np.exp(-tr / np.maximum(t1 * r ** opts.get("beta", 0.35), 1e-3))
        e2 = np.exp(-te / np.maximum(t2 * r ** opts.get("gamma_t2", 0.05), 1e-3))
        sig = np.sin(a) * (1 - e1) / np.maximum(1 - np.cos(a) * e1, 1e-8) * e2
        return sig.max(axis=(-2, -1), keepdims=True) / sig

    tissue = (t1 > 0) & (t2 > 0)
    k = np.where(tissue, kappa(b0) + kappa(b0 * (floor / b0) ** theta), 0.0)
    y = np.abs(want)
    return FFT_RTOL * (np.broadcast_to(k, y.shape) * y + y[np.isfinite(y)].max())


def bound(axis, theta):
    """The parity bound, of the output's max."""
    if axis == "susceptibility":
        return SUSCEPTIBILITY_RTOL_PER_PHASE * (1 + 2 * np.pi * theta)
    if axis == "b0_geometric_distortion":
        return B0_GEOMETRIC_RTOL
    if axis == "geometric_warp":
        return GEOMETRIC_WARP_RTOL
    if axis == "sar_limited_flip":
        return SAR_RTOL
    return FFT_RTOL


MASTER = 20261205
RNG = np.random.default_rng(12)
X = (RNG.standard_normal((3, 2, 16, 12)) + 1j * RNG.standard_normal((3, 2, 16, 12))).astype(
    np.complex64
)
B = X.shape[0]


def cases():
    for file, z in FILES.items():
        for key in z.files:
            if key.startswith("out__"):
                _, source, axis, variant, kind, theta = key.split("__")
                yield file, source, axis, variant, kind, float(theta)


def degrade(axis, x, theta, master=MASTER, **kw):
    out = np.empty_like(x)
    native.degrade_into("physics_registry", axis, x, out, theta, master, **with_voxel(axis, kw))
    return out


@pytest.mark.parametrize("file, source, axis, variant, kind, theta", sorted(cases()))
def test_parity_given_the_owner_draws(file, source, axis, variant, kind, theta):
    z = FILES[file]
    case = f"{source}__{axis}__{variant}__{kind}__{theta}"
    draws = {k.rsplit("__", 1)[1]: z[k] for k in z.files if k.startswith(f"draw__{case}__")}
    opts = json.loads(str(z[f"opts__{axis}__{variant}"]))
    voxel = f"voxel__{axis}__{variant}"
    inputs = {"voxel_mm": json.loads(str(z[voxel]))} if voxel in z.files else {}
    pre = f"input__{axis}__{variant}__"
    inputs |= {k.removeprefix(pre): z[k] for k in z.files if k.startswith(pre)}
    x, want = z[f"x__{kind}"], z[f"out__{case}"]
    kw = {"options": opts, "draws": draws or None} | ({"inputs": inputs} if inputs else {})
    got = degrade(axis, x, theta, int(z["meta__master"]), **kw)
    assert got.dtype == want.dtype and got.shape == want.shape
    a, b = got.view(got.real.dtype), want.view(want.real.dtype)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.array_equal(a[np.isinf(b)], b[np.isinf(b)])
    f = np.isfinite(b)
    if theta == 0 and axis in IDENTITY_AT_ZERO:
        assert np.array_equal(a[f], b[f])
    else:
        tol = bound(axis, theta) * np.abs(b[f]).max()
        if axis == "cs_recon_artifacts":
            tol = cs_bound(opts) * np.abs(b[f]).max()
        if axis == "field_contrast":
            tol = field_contrast_bound(opts, inputs, theta, want)
            tol = (np.repeat(tol, 2, axis=-1) if want.dtype.kind == "c" else tol)[f]
        assert (np.abs(a[f] - b[f]) <= tol).all()


def uniform(axis, n, dtype):
    out = np.empty(n, dtype)
    native.stream_fill_uniform(MASTER, "degradation_axis", [axis], out, 0)
    return out


def normal(axis, n):
    out = np.empty(n, np.float32)
    native.stream_fill_normal(MASTER, "degradation_axis", [axis], out, 0)
    return out


LAYOUTS = {
    "respiratory_motion": lambda: {"t0": uniform("respiratory_motion", 1, np.float64)},
    "local_intermittent_motion": lambda: {
        "block": uniform("local_intermittent_motion", 1, np.float64),
        "rand": uniform("local_intermittent_motion", 8 * B, np.float32),
    },
    # (6 + max(2, H // 16) max(2, W // 16)) and (H // 16 + 1)(W // 16 + 1) normals per sample.
    "b0_geometric_distortion": lambda: {"randn": normal("b0_geometric_distortion", 10 * B)},
    "susceptibility": lambda: {"randn": normal("susceptibility", 2 * B)},
    # per_sample_rand(B, 4, 4) and torch.rand(B, 2 + 3 * 64).
    "chemical_shift_phase": lambda: {"rand": uniform("chemical_shift_phase", 16 * B, np.float32)},
    "magic_angle": lambda: {"rand": uniform("magic_angle", 194 * B, np.float32)},
    "b1_transmit": lambda: {"rand": uniform("b1_transmit", 16 * B, np.float32)},
    # torch.rand(3, n_modes, 1, 1) once per call.
    "geometric_warp": lambda: {"rand": uniform("geometric_warp", 15, np.float32)},
    "gradient_nonlinearity": lambda: {"randn": normal("gradient_nonlinearity", 20)},
    "gradwarp_residual": lambda: {"randn": normal("gradwarp_residual", 48 * B)},
    "gradient_scaling_drift": lambda: {
        "rand": uniform("gradient_scaling_drift", 3 * B, np.float32)
    },
    # Stride 32: the B0 field's 16 uniforms, then the fat field's.
    "imperfect_fat_sat": lambda: {
        "rand": uniform("imperfect_fat_sat", 32 * B, np.float32).reshape(B, 32)[:, :16].ravel(),
        "fat": uniform("imperfect_fat_sat", 32 * B, np.float32).reshape(B, 32)[:, 16:].ravel(),
    },
    "flow_voids": lambda: {"rand": uniform("flow_voids", 11 * B, np.float32)},
    # Stride 4: the centre's three uniforms, then z0.
    "metal_artifact": lambda: {
        "rand": uniform("metal_artifact", 4 * B, np.float32).reshape(B, 4)[:, :3].ravel(),
        "z0": uniform("metal_artifact", 4 * B, np.float32).reshape(B, 4)[:, 3].copy(),
    },
}


@pytest.mark.parametrize("axis", sorted(LAYOUTS))
@pytest.mark.parametrize("theta", [0.3, 0.8, 1.0])
def test_native_draws_are_the_stream_at_the_documented_layout(axis, theta):
    np.testing.assert_array_equal(
        degrade(axis, X, theta), degrade(axis, X, theta, draws=LAYOUTS[axis]())
    )


def fft2c(x):
    ax = (-2, -1)
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=ax), norm="ortho"), axes=ax)


def moved_lines(y):
    """Per sample, the phase-encode lines whose k-space differs from the input's."""
    d = np.abs(fft2c(y) - fft2c(X)).max(axis=(1, 3))
    return d > 1e-4 * np.abs(fft2c(X)).max()


def test_local_motion_moves_one_nested_block_of_lines():
    thetas = (0.2, 0.5, 0.8, 1.0)
    moved = [moved_lines(degrade("local_intermittent_motion", X, t)) for t in thetas]
    v = uniform("local_intermittent_motion", 1, np.float64)[0]
    h = X.shape[2]
    for t, m in zip(thetas, moved, strict=True):
        n = round(t * 0.3 * h)
        start = int(np.floor(v * (h - n)))
        block = np.zeros(h, bool)
        block[start : start + n] = True
        assert not (m & ~block).any() and m.any()
    for lo, hi in pairwise(moved):
        assert not (lo & ~hi).any()


def test_respiratory_shift_is_a_line_phase_linear_in_theta():
    # Without the AP scaling only the SI shift is left: r(2θ) = r(θ)^2 line by line.
    opts = {"peak_ap_scale": 0.0}
    k0 = fft2c(X)
    r1 = fft2c(degrade("respiratory_motion", X, 0.3, options=opts)) / k0
    r2 = fft2c(degrade("respiratory_motion", X, 0.6, options=opts)) / k0
    np.testing.assert_allclose(r2, r1**2, atol=2e-4)
    np.testing.assert_allclose(np.abs(r1), 1.0, atol=2e-4)


@pytest.mark.parametrize(
    "opts, match",
    [
        ({"si_axis": "slice"}, "needs a volume"),
        ({"si_axis": "ro"}, "distinct"),
        ({"trace": "square"}, "trace must be"),
        ({"reference": "inhale"}, "reference must be"),
        ({"peak_ap_scale": 1.0}, "peak_ap_scale"),
        ({"n_states": 1}, "n_states must be an int >= 2; got 1$"),
        ({"n_states": 16.0}, "n_states must be an int >= 2; got 16.0$"),
        ({"n_states": 2**60}, "n_states must be <= "),
    ],
)
def test_respiratory_options_raise_as_the_owner(opts, match):
    with pytest.raises(ValueError, match=match):
        degrade("respiratory_motion", X, 0.5, options=opts)


def test_respiratory_axes_take_none_as_the_default():
    np.testing.assert_array_equal(
        degrade("respiratory_motion", X, 0.7, options={"si_axis": None, "ap_axis": None}),
        degrade("respiratory_motion", X, 0.7),
    )


def test_susceptibility_phase_is_linear_in_theta():
    # Native draws do not depend on θ, so the field does not: angle(y / x) / θ is one map.
    r1 = degrade("susceptibility", X, 0.2) / X
    r2 = degrade("susceptibility", X, 0.4) / X
    np.testing.assert_allclose(np.angle(r1) / 0.2, np.angle(r2) / 0.4, atol=1e-4)
    assert (np.abs(r2) <= np.abs(r1) + 1e-6).all()


@pytest.mark.parametrize(
    "axis, opts, ff",
    [
        ("b0_drift", {}, None),
        ("b0_drift", {"sequence": "epi", "esp_s": 0.0007}, None),
        ("chemical_shift", {"fat_fraction": 0.5}, 0.5),
    ],
)
def test_line_shifts_are_linear_in_theta(axis, opts, ff):
    # The k-space factor is exp(-2πi f d θ): r(2θ) = r(θ)^2 (chemical_shift: its fat part).
    k0 = fft2c(X)

    def r(t):
        q = fft2c(degrade(axis, X, t, options=opts)) / k0
        return q if ff is None else (q - (1 - ff)) / ff

    np.testing.assert_allclose(r(0.6), r(0.3) ** 2, atol=5e-4)


def test_b0_geometric_displacement_grows_with_theta():
    base = degrade("b0_geometric_distortion", X, 0.0)
    moved = [
        np.linalg.norm(degrade("b0_geometric_distortion", X, t) - base) for t in (0.2, 0.5, 1.0)
    ]
    assert moved[0] > 0 and all(a < b for a, b in pairwise(moved))


@pytest.mark.parametrize("axis", sorted(VOXEL_AXES))
def test_voxel_mm_is_required_never_assumed(axis):
    with pytest.raises(ValueError, match="voxel_mm"):
        degrade(axis, X, 0.5, inputs={})
    with pytest.raises(ValueError, match="three positive sizes"):
        degrade(axis, X, 0.5, inputs={"voxel_mm": (1.0, 0.0, 1.0)})


def test_an_input_the_op_does_not_read_raises():
    with pytest.raises(TypeError, match='takes no input "vessel_map"'):
        degrade("respiratory_motion", X, 0.5, inputs={"voxel_mm": None, "vessel_map": X.real})
    with pytest.raises(TypeError, match='takes no input "voxel_mm"'):
        degrade("chemical_shift", X, 0.5, inputs={"voxel_mm": (1.0, 1.0, 1.0)})


def test_the_unit_voxel_given_is_the_unknown_voxel():
    # Owners whose result reads the size: b1_transmit's grid is per-FOV without one, flow_voids'
    # slice defaults to 5 mm, gradwarp_residual's grid is in mm, and the SENSE axes' coil maps sit
    # on the field grid, normalised by the largest half-extent in mm.
    t1 = np.full(X.shape[2:], 800.0, np.float32)
    needs = {"imperfect_inversion": ({"ti_ms": 600.0}, {"qmaps.t1": t1, "qmaps.pd": t1 / 800})}
    reads_size = {"b1_transmit", "flow_voids", "gradwarp_residual", "gfactor_noise"}
    for axis in sorted(VOXEL_AXES - reads_size - {"pi_residual_aliasing"}):
        opts, maps = needs.get(axis, (None, {}))
        np.testing.assert_array_equal(
            degrade(axis, X, 0.7, options=opts, inputs={"voxel_mm": None, **maps}),
            degrade(axis, X, 0.7, options=opts, inputs={"voxel_mm": [1.0, 1.0, 1.0], **maps}),
        )


C3 = (RNG.standard_normal((2, 3, 16, 12)) + 1j * RNG.standard_normal((2, 3, 16, 12))).astype(
    np.complex64
)


@pytest.mark.parametrize(
    "cov, match",
    [
        (np.eye(2), "must be 3 x 3 for 3 coils"),
        (np.array([[2, 1, 0], [0, 2, 0], [0, 0, 2]], float), "must be Hermitian"),
        (np.diag([1.0, -1.0, 1.0]), "must be positive definite"),
    ],
)
def test_coil_covariance_is_checked_as_the_owner(cov, match):
    with pytest.raises(ValueError, match=match):
        degrade("correlated_coil_noise", C3, 0.5, inputs={"coil_covariance": cov})


def test_coil_covariance_in_any_units_is_one_factor():
    cov = np.array([[2.0, 0.5j, 0], [-0.5j, 2.0, 0.3], [0, 0.3, 2.0]])
    np.testing.assert_array_equal(
        degrade("correlated_coil_noise", C3, 0.5, inputs={"coil_covariance": cov}),
        degrade("correlated_coil_noise", C3, 0.5, inputs={"coil_covariance": 7.0 * cov}),
    )


def test_a_vessel_map_must_have_the_input_rank():
    with pytest.raises(ValueError, match="rank 4 like the input; got rank 2"):
        degrade("flow_ghosts", X, 0.5, inputs={"vessel_map": np.ones((16, 12), np.float32)})
    with pytest.raises(ValueError, match="does not broadcast"):
        degrade("flow_ghosts", X, 0.5, inputs={"vessel_map": np.ones((2, 1, 16, 12), np.float32)})


def test_a_zero_fat_map_is_the_water_image():
    zero = np.zeros((1, 1, 16, 12), np.float32)
    np.testing.assert_array_equal(
        degrade("chemical_shift", X, 0.6, inputs={"fat_fraction_map": zero}), X
    )


def test_external_b0_field_is_refused_as_the_owner_drops_it():
    # _delegate_b0_geometric swallows it in **kw and runs the synthetic field.
    with pytest.raises(TypeError, match='takes no input "external_b0_field"'):
        degrade("b0_geometric_distortion", X, 0.5, inputs={"external_b0_field": X.real})


@pytest.mark.parametrize("axis, sign", [("chemical_shift_phase", -1), ("magic_angle", 1)])
def test_the_gain_is_monotone_in_theta(axis, sign):
    # Neither field depends on θ: fat-water moves from in- to opposed-phase, T2_magic grows.
    mags = [np.abs(degrade(axis, X, t)) for t in (0.0, 0.3, 0.6, 1.0)]
    for lo, hi in pairwise(mags):
        assert (sign * (hi - lo) >= -1e-6).all()
    assert (np.abs(mags[-1] - mags[0]) > 1e-3).any()


def test_every_ported_voxel_op_requires_voxel_mm():
    # The owners' VoxelSliceKernel set: a geometry's voxel size must never default to 1 mm.
    spec = pytest.importorskip("spectramr.infrastructure.physics.degradations.spec")
    registry = pytest.importorskip("spectramr.infrastructure.physics.degradations")
    geometry = pytest.importorskip("spectramr.infrastructure.physics.degradations.geometry")
    ported = {
        a for s, a, st in native.degrade_table() if s == "physics_registry" and st == "ported"
    }
    voxel = {
        name
        for name, d in registry.DEGRADATION_REGISTRY.items()
        if isinstance(
            d.implementations.get(geometry.AcquisitionMode.SLICE_2D), spec.VoxelSliceKernel
        )
    }
    assert voxel & ported == VOXEL_AXES & ported
    for axis in sorted(voxel & ported):
        out = np.empty_like(X)
        with pytest.raises(ValueError, match="voxel_mm"):
            native.degrade_into("physics_registry", axis, X, out, 0.5, MASTER)


def test_spin_echo_transmit_loss_grows_with_theta_inside_the_support_only():
    # sin³(κ 90°) <= 1 with equality at κ = 1, and |κ - 1| is θ times a fixed map.
    m = np.abs(X).max(axis=1, keepdims=True)
    inside = np.broadcast_to(m > 0.05 * m.max(axis=(2, 3), keepdims=True), X.shape)
    for axis in ("b1_transmit", "dielectric_b1"):
        opts = {"b0_T": 7.0} if axis == "dielectric_b1" else {}
        kw = {"options": opts, "inputs": {"voxel_mm": (2.0, 6.0, 7.0)}}
        gains = [np.abs(degrade(axis, X, t, **kw)) / np.abs(X) for t in (0.2, 0.5, 1.0)]
        for g in gains:
            assert (g[inside] <= 1 + 1e-6).all()
            np.testing.assert_array_equal(g[~inside], 1.0)
        for lo, hi in pairwise(gains):
            assert (hi[inside] <= lo[inside] + 1e-6).all()
        assert (gains[-1][inside] < 1 - 1e-3).any()


def test_metal_void_is_nested_in_theta():
    # Huge bandwidths leave a negligible shift, so the output is x times the void mask.
    opts = {"readout_bw_hz_per_px": 1e12, "rf_bandwidth_hz": 1e12}
    tiny = 1e-6 * np.abs(X).max()
    voids = [np.abs(degrade("metal_artifact", X, t, options=opts)) <= tiny for t in (0.3, 0.6, 1.0)]
    for lo, hi in pairwise(voids):
        assert not (lo & ~hi).any()
    assert voids[-1].sum() > voids[0].sum() > 0


@pytest.mark.parametrize(
    "axis, opts, match",
    [
        ("b1_transmit", {"sequence": "gre"}, "needs fa_deg"),
        ("b1_transmit", {"sequence": "gre", "fa_deg": 130.0}, "fa_deg must be in"),
        ("b1_transmit", {"fa_deg": 30.0}, "would be ignored"),
        ("b1_transmit", {"sequence": "epi"}, "no transmit signal model"),
        ("dielectric_b1", {"eps_r": 0.0}, "must be positive"),
        ("metal_artifact", {"te_ms": 0.0}, "te_ms must be > 0"),
        ("metal_artifact", {"delta_chi_ppm": 0.0}, "finite and non-zero"),
    ],
)
def test_transmit_and_metal_options_raise_as_the_owner(axis, opts, match):
    with pytest.raises(ValueError, match=match):
        degrade(axis, X, 0.5, options=opts)


def test_geometric_warp_peak_displacement_is_linear_in_theta():
    # One field per call: the warp of a ramp image moves by θ amp at the peak, never more.
    w = X.shape[3]
    ramp = np.ascontiguousarray(np.broadcast_to(np.arange(w, dtype=np.complex64), X.shape))
    moved = [np.abs(degrade("geometric_warp", ramp, t) - ramp).real for t in (0.05, 0.1)]
    for t, m in zip((0.05, 0.1), moved, strict=True):
        assert m.max() <= t * 16.0 + 1e-4
    assert (moved[1] >= moved[0] - 1e-4).all() and moved[1].max() > moved[0].max()


def test_many_respiratory_states_render_only_the_used_levels():
    # 2**40 states: a level table of that size would never finish; only the lines' levels render.
    y = degrade("respiratory_motion", X, 0.7, options={"n_states": 2**40})
    assert np.isfinite(y).all()


def test_many_pulsatile_bins_render_only_the_used_bins():
    y = degrade("pulsatile_motion", X, 0.7, options={"n_phase_bins": 2**40})
    assert np.isfinite(y).all()
