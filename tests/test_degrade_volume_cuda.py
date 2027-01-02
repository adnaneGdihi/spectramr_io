"""The volume degradations on a device batch (``spectramr_io.gpu_volume``) against the host call.

Both run the same host plan, so the native draws agree and only the arithmetic can differ: the
gain axes and the multislice taps are bitwise given the plan, the trilinear warp and the seeded
field (``rt_sincos`` against ``sincos_f32``) too, and the FFT axes (3-D ``through_plane_pve`` as a
CGEMM, ``spin_history``) hold the FFT's rounding. These tests run on a GPU node and skip elsewhere.
"""

from __future__ import annotations

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import gpu

GPU = pytest.mark.skipif(
    not (
        gpu.available() and torch.cuda.is_available() and hasattr(nat._native, "gpu_degrade_volume")
    ),
    reason="needs a CUDA device and a --features cuda build",
)
SEED = 20261218
MS = {"mode": "multislice_2d", "voxel_mm": [3.0, 1.0, 1.0], "slice_thickness_mm": 2.2}
MS_SEQ = {"mode": "multislice_2d", "slice_order": "sequential"}
VOL = {"mode": "volume_3d", "voxel_mm": [2.0, 1.0, 1.0], "line_order": "centric"}
VOL_KZ = {"mode": "volume_3d", "voxel_mm": [2.0, 1.0, 1.0], "line_order": "kz_inner"}

# (axis, geometry, relative tolerance against the host)
CASES = [
    ("through_plane_pve", MS, 1e-6),
    ("through_plane_pve", MS_SEQ, 1e-6),
    ("through_plane_pve", VOL, 2e-5),
    ("slice_crosstalk", MS, 1e-6),
    ("slice_crosstalk", MS_SEQ, 1e-6),
    ("off_resonance_slice_shift", MS, 1e-6),
    ("off_resonance_slice_shift", VOL, 1e-6),
    ("spin_history", MS, 5e-5),
    ("spin_history", MS_SEQ, 5e-5),
    ("spin_history", VOL, 5e-5),
    ("spin_history", VOL_KZ, 5e-5),
    ("inflow_enhancement", MS, 1e-6),
    ("inflow_enhancement", VOL, 1e-6),
    ("complex_gaussian", MS, 1e-6),
    ("complex_gaussian", VOL, 1e-6),
    ("rician", MS, 2e-6),
    ("rician", VOL, 2e-6),
    ("emi", MS, 5e-5),
    ("emi", VOL, 5e-5),
    ("resolution_snr", MS, 5e-5),
    ("resolution_snr", VOL, 5e-5),
    ("spike", VOL, 5e-5),
    ("spike", VOL_KZ, 5e-5),
]
# The folded axes are the 2-D stage: its tolerances (``test_degrade_cuda*.py``).
CASES += [
    (axis, geom, tol)
    for axes, geoms, tol in [
        (("radial_undersamp", "nyquist_ghost", "t2star_blur", "stimulated_echo"), (MS, VOL), 2e-5),
        (("chemical_shift",), (MS, VOL), 1e-5),
        (("eddy",), (MS,), 1e-5),
        (("cs_recon_artifacts",), (MS,), 1e-4),
        (
            (
                "cartesian_undersamp",
                "vd_undersamp",
                "vd_cartesian",
                "gibbs",
                "partial_fourier",
                "iq_ghost",
                "fov_foldover",
                "tse_t2_blur",
                "t1_shot_blur",
                "recon_apodization",
                "zero_fill_interp",
            ),
            (MS,),
            2e-5,
        ),
        # The 3-D k-space mask and window axes (``volume::kspace``).
        (
            (
                "cartesian_undersamp",
                "vd_undersamp",
                "vd_cartesian",
                "gibbs",
                "partial_fourier",
                "eddy",
                "recon_apodization",
                "zero_fill_interp",
                "iq_ghost",
                "fov_foldover",
                "tse_t2_blur",
                "t1_shot_blur",
            ),
            (VOL,),
            2e-5,
        ),
        (("tse_t2_blur", "t1_shot_blur"), (VOL_KZ,), 2e-5),
        (("cs_recon_artifacts",), (VOL,), 1e-4),
    ]
    for axis in axes
    for geom in geoms
]
# The receive chain: the host's plan on the device's FFT; white noise is drawn on the folded stack.
CASES += [
    (axis, geom, tol)
    for axes, geoms, tol in [
        (("adc_clipping",), (MS, VOL), 5e-5),
        (("receiver_gain_drift", "coil_dropout", "emi_burst"), (MS, MS_SEQ, VOL, VOL_KZ), 5e-5),
        (("correlated_coil_noise", "antialias_rolloff"), (MS, VOL), 2e-5),
    ]
    for axis in axes
    for geom in geoms
]
# The motion axes: every line order (an interleaved stack folds the three schedules).
MOTION = [
    "gradient_scaling_drift",
    "local_intermittent_motion",
    "mechanical_vibration",
    "pulsatile_motion",
    "random_motion",
    "respiratory_motion",
    "rigid_motion",
    "sudden_motion",
    "translation_drift",
]
CASES += [(axis, geom, 5e-6) for axis in MOTION for geom in (MS, MS_SEQ, VOL, VOL_KZ)]
# The field and geometry axes: bitwise given the plan, but for the susceptibility FFT.
FIELD_MAPS = (
    "b0",
    "b0_geometric_distortion",
    "bias",
    "coil_miscal",
    "concomitant_phase",
    "geometric_warp",
    "gradient_nonlinearity",
    "magic_angle",
)
VOL_PE = {"mode": "volume_3d", "b0_axis": "pe"}
SHAPES = [(2, 2, 7, 24, 20), (1, 3, 5, 17, 13)]


def _x(shape, dtype):
    rng = np.random.default_rng(sum(shape))
    z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    z[..., 3:9, 4:10] += 3.0
    return z.astype(np.complex64) if dtype == "complex64" else np.abs(z).astype(np.float32)


def _host(axis, x, theta, geom, options=None, inputs=None):
    out = np.empty_like(x)
    nat._native.degrade_volume_into(axis, x, out, theta, SEED, geom, options, None, inputs)
    return out


def _dev(axis, x, theta, geom, options=None, inputs=None):
    from spectramr_io.gpu_volume import degrade_volume

    y = degrade_volume(
        axis, torch.from_numpy(x).cuda(), theta, SEED, geom, options=options, inputs=inputs
    )
    return y.cpu().numpy()


def _relmax(a, b):
    scale = max(float(np.abs(b).max()), 1e-30)
    return float(np.abs(a.astype(np.complex128) - b.astype(np.complex128)).max()) / scale


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize(
    ("axis", "geom", "tol"), CASES, ids=lambda v: v if isinstance(v, str) else None
)
def test_device_matches_the_host(axis, geom, tol, shape, dtype):
    x = _x(shape, dtype)
    for theta in (1.0, 0.35):
        want = _host(axis, x, theta, geom)
        got = _dev(axis, x, theta, geom)
        assert got.dtype == want.dtype
        assert _relmax(got, want) <= tol, (axis, theta)


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("shape", [*SHAPES, (2, 1, 1, 9, 33), (1, 2, 40, 36, 18)], ids=str)
@pytest.mark.parametrize("axis", FIELD_MAPS)
def test_a_field_axis_is_the_hosts_bitwise(axis, shape, dtype):
    x = _x(shape, dtype)
    for geom in (MS, VOL) if axis == "concomitant_phase" else (MS, MS_SEQ, VOL, VOL_PE):
        for theta in (1.0, 0.35):
            got = _dev(axis, x, theta, geom)
            np.testing.assert_array_equal(got, _host(axis, x, theta, geom))


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("shape", [*SHAPES, (2, 1, 1, 9, 33), (1, 2, 40, 36, 18)], ids=str)
@pytest.mark.parametrize("geom", [MS, MS_SEQ, VOL, VOL_PE], ids=["ms", "seq", "vol", "pe"])
def test_susceptibility_matches_the_host(geom, shape, dtype):
    x = _x(shape, dtype)
    for theta in (1.0, 0.35):
        want = _host("susceptibility", x, theta, geom)
        assert _relmax(_dev("susceptibility", x, theta, geom), want) <= 1e-5


@GPU
def test_field_options_and_the_foreground_mask_reach_the_device():
    x = _x(SHAPES[0], "complex64")
    b, _, d, h, w = SHAPES[0]
    for axis, opts in [
        ("b0", {"strength": 0.3}),
        ("b0_geometric_distortion", {"b0_strength": 0.5, "dwell_time": 2e-5}),
        ("bias", {"max_log_b": 1.2}),
        ("coil_miscal", {"max_relative_error": 0.4}),
        ("concomitant_phase", {"b0_T": 0.1, "duration_ms": 9.0}),
        ("geometric_warp", {"n_modes": 7, "max_amplitude_px": 3.0}),
        ("gradient_nonlinearity", {"max_severity": 3e-4}),
        ("magic_angle", {"collagen_fraction": 1.0, "te": 35.0}),
    ]:
        got = _dev(axis, x, 0.9, MS, options=opts)
        np.testing.assert_array_equal(got, _host(axis, x, 0.9, MS, options=opts), err_msg=axis)
    for shape in ((b, 1, d, h, w), (1, d, h, w)):
        mask = (np.random.default_rng(4).uniform(size=shape) > 0.4).astype(np.float32)
        inp = {"foreground_mask": mask}
        got = _dev("magic_angle", x, 1.0, VOL, inputs=inp)
        np.testing.assert_array_equal(got, _host("magic_angle", x, 1.0, VOL, inputs=inp))
    zero = np.zeros_like(x)
    np.testing.assert_array_equal(_dev("magic_angle", zero, 1.0, VOL), zero)


@GPU
@pytest.mark.parametrize(
    "axis", ["through_plane_pve", "spin_history", "inflow_enhancement", *MOTION]
)
def test_theta_zero_is_the_identity(axis):
    x = _x(SHAPES[0], "complex64")
    np.testing.assert_array_equal(_dev(axis, x, 0.0, MS), x)
    r = _x(SHAPES[0], "float32")
    np.testing.assert_array_equal(_dev(axis, r, 0.0, MS), r)


@GPU
def test_inputs_reach_the_device():
    shape = SHAPES[0]
    b, _, d, h, w = shape
    x = _x(shape, "complex64")
    rng = np.random.default_rng(1)
    b0 = {"b0_map_hz": (rng.standard_normal((b, 1, d, h, w)) * 150).astype(np.float32)}
    for geom in (MS, VOL):
        want = _host("off_resonance_slice_shift", x, 0.8, geom, inputs=b0)
        assert _relmax(_dev("off_resonance_slice_shift", x, 0.8, geom, inputs=b0), want) <= 1e-6
    ves = {"vessel_map": rng.uniform(-0.2, 1.2, (1, 1, d, h, w)).astype(np.float32)}
    want = _host("inflow_enhancement", x, 0.6, VOL, inputs=ves)
    assert _relmax(_dev("inflow_enhancement", x, 0.6, VOL, inputs=ves), want) <= 1e-6


@GPU
@pytest.mark.parametrize("geom", [MS, VOL], ids=["ms", "vol"])
def test_a_folded_fat_map_reaches_the_device(geom):
    b, _, d, h, w = SHAPES[0]
    x = _x(SHAPES[0], "complex64")
    fat = np.random.default_rng(2).uniform(0.0, 0.4, (b, 1, d, h, w)).astype(np.float32)
    inp = {"fat_fraction_map": fat}
    want = _host("chemical_shift", x, 0.8, geom, inputs=inp)
    assert _relmax(_dev("chemical_shift", x, 0.8, geom, inputs=inp), want) <= 1e-5


@GPU
@pytest.mark.parametrize("geom", [MS, VOL, VOL_KZ], ids=["ms", "vol", "kz"])
def test_a_partial_coil_dropout_matches_the_host(geom):
    x = _x(SHAPES[0], "complex64")
    opts = {"mode": "partial"}
    want = _host("coil_dropout", x, 1.0, geom, options=opts)
    assert _relmax(_dev("coil_dropout", x, 1.0, geom, options=opts), want) <= 5e-5


def _centred(y, geom):
    axes = (-3, -2, -1) if geom["mode"] == "volume_3d" else (-2, -1)
    k = np.fft.fftn(np.fft.ifftshift(y.astype(np.complex128), axes), axes=axes, norm="ortho")
    k = np.fft.fftshift(k, axes)
    return np.stack([k.real, k.imag])


# A rounding quantiser: the two FFTs' rounding decides a k-space value that sits on a tie, by one
# step, so the image tolerance of the other axes does not apply.
@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("geom", [MS, VOL], ids=["ms", "vol"])
def test_adc_quantization_differs_from_the_host_only_at_ties(geom, shape, dtype):
    x = _x(shape, dtype)
    z = x.astype(np.complex64)
    k = _centred(z, geom)
    peak = np.abs(k).max(axis=(0, 2, 3, 4, 5)).reshape(1, -1, 1, 1, 1, 1)
    for theta in (1.0, 0.35):
        step = peak / float(np.float32(2.0 ** (15.0 - 12.0 * theta)))
        want = _host("adc_quantization", z, theta, geom)
        got = _dev("adc_quantization", z, theta, geom)
        levels = [_centred(y, geom) / step for y in (want, got)]
        for level in levels:  # both sit on the grid of the same full scale
            assert np.abs(level - np.round(level)).max() < 1e-2, theta
        diff = np.round(levels[1]) - np.round(levels[0])
        tie = np.abs(k / step - np.floor(k / step) - 0.5)
        off = diff != 0
        print(
            f"quantization theta={theta} {shape} {geom['mode']}: {int(off.sum())} of {off.size} "
            f"components differ, max {np.abs(diff).max():.0f} LSB, "
            f"max tie distance {tie[off].max(initial=0.0):.1e} LSB"
        )
        assert np.abs(diff).max() <= 1 and (tie[off] < 1e-3).all(), theta
        if dtype == "float32":
            for run, y in ((_host, want), (_dev, got)):
                assert _relmax(run("adc_quantization", x, theta, geom), np.abs(y)) <= 1e-6


@GPU
def test_options_reach_the_device():
    x = _x(SHAPES[1], "complex64")
    for axis, opts in [
        ("spin_history", {"fa_deg": 60.0, "tr_ms": 20.0, "peak_dz_mm": 9.0}),
        ("slice_crosstalk", {"tr_ms": 200.0, "max_sigma_per_thickness": 0.8}),
        ("off_resonance_slice_shift", {"bw_rf_hz": 600.0, "peak_hz": 350.0}),
        ("inflow_enhancement", {"max_velocity_cm_s": 20.0, "fa_deg": 70.0}),
    ]:
        want = _host(axis, x, 0.9, MS, options=opts)
        assert _relmax(_dev(axis, x, 0.9, MS, options=opts), want) <= 5e-5, axis


@GPU
@pytest.mark.parametrize("geom", [MS, MS_SEQ, VOL], ids=["ms", "seq", "vol"])
@pytest.mark.parametrize(
    ("axis", "options"),
    [
        ("rigid_motion", {"max_rotation": 0.0, "max_translation": 2.5}),
        ("respiratory_motion", {"si_axis": "pe", "ap_axis": "slice"}),
        ("respiratory_motion", {"si_axis": "ro", "ap_axis": "pe", "peak_ap_scale": 0.0}),
        ("respiratory_motion", {"trace": "constant"}),
        ("gradient_scaling_drift", {"static_fraction": 1.0}),
        ("mechanical_vibration", {"axis": "pe"}),
    ],
)
def test_motion_options_reach_the_device(axis, options, geom):
    # A one-slice stack has no extent along D: every displacement there is dropped.
    for shape in (SHAPES[0], (2, 1, 1, 16, 11)):
        x = _x(shape, "complex64")
        want = _host(axis, x, 1.0, geom, options)
        assert _relmax(_dev(axis, x, 1.0, geom, options), want) <= 2e-5


@GPU
def test_a_non_finite_voxel_spreads_over_a_pose_as_on_the_host():
    x = _x(SHAPES[0], "complex64")
    x[0, 0, 2, 5, 5] = np.nan
    for axis in MOTION:
        for geom in (MS_SEQ, VOL):
            got, want = _dev(axis, x, 0.8, geom), _host(axis, x, 0.8, geom)
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=axis)


@GPU
def test_refusals_are_the_hosts():
    x = _x(SHAPES[0], "complex64")
    for axis, geom, opts, err in [
        ("slice_crosstalk", VOL, None, "does not support acquisition mode volume_3d"),
        ("spin_history", MS, {"fa_deg": 200.0}, "fa_deg must be in"),
        ("rigid_motion", VOL, {"max_rotation": -1.0}, "limits must be >= 0"),
        ("slice_pve", MS, None, "has no volume realisation"),
        ("b0_geometric_distortion", VOL, {"dwell_time": 0.0}, "dwell_time must be > 0 s"),
    ]:
        with pytest.raises(ValueError, match=err):
            _host(axis, x, 0.5, geom, options=opts)
        with pytest.raises(ValueError, match=err):
            _dev(axis, x, 0.5, geom, options=opts)


@GPU
def test_the_host_call_names_the_device_path():
    x = torch.zeros(1, 1, 2, 4, 4, dtype=torch.complex64, device="cuda")
    with pytest.raises(RuntimeError, match="gpu_volume.degrade_volume"):
        nat._native.degrade_volume_into("through_plane_pve", x, x.clone(), 0.5, SEED, MS)


@GPU
@pytest.mark.parametrize(
    "axis",
    [
        "through_plane_pve",
        "off_resonance_slice_shift",
        "spin_history",
        "rician",
        "emi",
        "resolution_snr",
        "radial_undersamp",
        "chemical_shift",
        "adc_clipping",
        "receiver_gain_drift",
        "coil_dropout",
        "emi_burst",
        "correlated_coil_noise",
        *MOTION,
        *FIELD_MAPS,
        "susceptibility",
    ],
)
@pytest.mark.parametrize("geom", [MS, VOL], ids=["ms", "vol"])
def test_deterministic_and_never_syncs(axis, geom):
    from spectramr_io.gpu_volume import degrade_volume

    x = torch.from_numpy(_x(SHAPES[0], "complex64")).cuda()
    degrade_volume(axis, x, 0.7, SEED, geom)  # compile and plan outside the check
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        a = degrade_volume(axis, x, 0.7, SEED, geom)
        b = degrade_volume(axis, x, 0.7, SEED, geom)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(a.view(torch.float32), b.view(torch.float32))


@GPU
@pytest.mark.parametrize("axes", ["slice", "both"])
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
def test_a_slice_fold_matches_the_host(axes, dtype):
    x = _x(SHAPES[0], dtype)
    opts = {"axes": axes}
    want = _host("fov_foldover", x, 0.8, VOL, options=opts)
    assert _relmax(_dev("fov_foldover", x, 0.8, VOL, options=opts), want) <= 2e-5


@GPU
@pytest.mark.parametrize("dtype", ["complex64", "float32"])
def test_a_fold_of_nothing_keeps_the_sign(dtype):
    x = _x(SHAPES[0], dtype) - 1
    assert x.real.min() < 0
    np.testing.assert_array_equal(_dev("fov_foldover", x, 0.0, VOL), x)


@GPU
@pytest.mark.parametrize("levels", [0, 1, 3])
def test_cs_haar_levels_match_the_host(levels):
    x = _x(SHAPES[1], "complex64")
    opts = {"wavelet_levels": levels, "iterations": 5}
    want = _host("cs_recon_artifacts", x, 0.8, VOL, options=opts)
    assert _relmax(_dev("cs_recon_artifacts", x, 0.8, VOL, options=opts), want) <= 1e-4


@GPU
def test_cs_spreads_a_non_finite_value_over_its_volume():
    x = _x(SHAPES[0], "complex64")
    x[0, 1, 2, 3, 4] = np.nan
    got = _dev("cs_recon_artifacts", x, 0.8, VOL)
    assert np.isnan(got[0, 1]).all()
