"""The motion axes on volumes and multislice stacks: the owner's outputs given its draws
(``gen_degrade_volume_motion_golden.py``), its refusals, the θ = 0 identity and the native draws.
With an owner tree on the path the sweep runs over more shapes and thetas.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")

GOLDENS = Path(__file__).parent / "goldens"
GOLD = np.load(GOLDENS / "degrade_volume_motion_golden.npz")
X = GOLD["x"]
SEED = int(GOLD["seed"])
THETA = 0.8
GEOMS = {
    "ms": {"mode": "multislice_2d", "voxel_mm": [3.0, 1.0, 1.5]},
    "seq": {"mode": "multislice_2d", "slice_order": "sequential"},
    "vol": {"mode": "volume_3d", "voxel_mm": [2.0, 1.0, 1.5]},
    "centric": {"mode": "volume_3d", "line_order": "centric"},
}
CASES = {
    "translation_drift": ("translation_drift", {}),
    "sudden_motion": ("sudden_motion", {}),
    "random_motion": ("random_motion", {}),
    "rigid_motion": ("rigid_motion", {}),
    "rigid_shift_only": ("rigid_motion", {"max_rotation": 0.0, "max_translation": 2.5}),
    "pulsatile_motion": ("pulsatile_motion", {}),
    "respiratory_motion": ("respiratory_motion", {}),
    "respiratory_pe": (
        "respiratory_motion",
        {"si_axis": "pe", "ap_axis": "ro", "trace": "sinusoid", "reference": "exhale"},
    ),
    "respiratory_ro": ("respiratory_motion", {"si_axis": "ro", "ap_axis": "slice"}),
    "respiratory_shift": (
        "respiratory_motion",
        {"si_axis": "pe", "ap_axis": "ro", "peak_ap_scale": 0.0},
    ),
    "local_intermittent_motion": ("local_intermittent_motion", {"max_block_fraction": 0.8}),
    "gradient_scaling_drift": ("gradient_scaling_drift", {"max_scale": 0.1, "n_states": 4}),
    "gradient_scaling_static": ("gradient_scaling_drift", {"static_fraction": 1.0}),
    "mechanical_vibration": ("mechanical_vibration", {"frequency_hz": 23.0}),
}
AXES = sorted({axis for axis, _ in CASES.values()})
RTOL = 2e-6  # measured: below 5e-7 on the goldens


def _volume(axis, x, geom, theta=THETA, options=None, draws=None, seed=SEED, inputs=None):
    out = np.empty_like(x)
    nat.degrade_volume_into(axis, x, out, theta, seed, geom, options, draws, inputs)
    return out


def _relmax(a, b):
    return float(np.abs(a - b).max()) / max(float(np.abs(b).max()), 1e-30)


def _same(got, want, tol=RTOL):
    err = _relmax(got, want)
    assert err <= tol, err


@pytest.mark.parametrize("mode", GEOMS)
@pytest.mark.parametrize("case", CASES)
def test_the_owners_output_given_its_draws(case, mode):
    axis, options = CASES[case]
    prefix = f"draw__{case}__{mode}__"
    draws = {k[len(prefix) :]: GOLD[k] for k in GOLD.files if k.startswith(prefix)}
    want = GOLD[f"{case}__{mode}"]
    _same(_volume(axis, X, GEOMS[mode], options=options, draws=draws or None), want)


def _generator_module():
    pytest.importorskip("spectramr.infrastructure.physics.degradations.registry")
    path = GOLDENS / "gen_degrade_volume_motion_golden.py"
    spec = importlib.util.spec_from_file_location("gen_volume_motion", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("dtype", ["complex64", "float32"])
@pytest.mark.parametrize("shape", [(1, 1, 1, 16, 9), (2, 1, 5, 11, 13), (1, 3, 6, 8, 10)], ids=str)
@pytest.mark.parametrize("mode", GEOMS)
def test_the_live_owner_over_shapes_and_thetas(mode, shape, dtype):
    gen = _generator_module()
    assert (gen.CASES, gen.GEOMS) == (CASES, GEOMS)
    x = gen.phantom(shape)
    x = x if dtype == "complex64" else np.abs(x)
    for axis, options in CASES.values():
        draws = gen.draws_of(axis, SEED, shape, GEOMS[mode])
        np.testing.assert_array_equal(_volume(axis, x, GEOMS[mode], 0.0, options), x)
        for theta in (0.5, 1.0):
            want = gen.owner(axis, x, theta, SEED, GEOMS[mode], options)
            got = _volume(axis, x, GEOMS[mode], theta, options, draws or None)
            _same(got, want if dtype == "complex64" else np.abs(want))
        if dtype == "complex64":
            bad = x.copy()
            bad[0, 0, -1, 3, 4] = np.nan
            want = gen.owner(axis, bad, 1.0, SEED, GEOMS[mode], options)
            got = _volume(axis, bad, GEOMS[mode], 1.0, options, draws or None)
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=axis)


@pytest.mark.parametrize("mode", GEOMS)
@pytest.mark.parametrize("axis", AXES)
def test_theta_zero_is_the_input_and_a_native_call_repeats(axis, mode):
    geom = GEOMS[mode]
    np.testing.assert_array_equal(_volume(axis, X, geom, theta=0.0), X)
    a = _volume(axis, X, geom)
    np.testing.assert_array_equal(a, _volume(axis, X, geom))
    if axis not in ("translation_drift", "sudden_motion"):
        # The pulse is quantised, so two seeds may share every line's bin.
        others = [_volume(axis, X, geom, seed=SEED + k) for k in range(1, 9)]
        assert max(_relmax(y, a) for y in others) > 1e-4
    real = np.abs(X)
    got = _volume(axis, real, geom)
    assert got.dtype == np.float32
    _same(got, np.abs(_volume(axis, real.astype(np.complex64), geom)))


@pytest.mark.parametrize("axis", ["translation_drift", "sudden_motion", "random_motion"])
def test_an_interleaved_stack_runs_the_slice_axis_and_a_sequential_one_does_not(axis):
    b, c, d, h, w = X.shape
    folded = np.empty((b, c * d, h, w), np.complex64)
    flat = X.reshape(folded.shape)
    nat.degrade_into("physics_registry", axis, flat, folded, THETA, SEED)
    np.testing.assert_array_equal(_volume(axis, X, GEOMS["ms"]), folded.reshape(X.shape))
    assert _relmax(_volume(axis, X, GEOMS["seq"]), folded.reshape(X.shape)) > 1e-2


@pytest.mark.parametrize("mode", GEOMS)
def test_a_non_finite_voxel_spreads_over_whole_encodings(mode):
    x = X.copy()
    x[0, 0, 1, 3, 4] = np.nan
    for axis in AXES:
        bad = ~np.isfinite(_volume(axis, x, GEOMS[mode]))
        whole = bad if mode in ("ms", "seq") else bad.reshape(*bad.shape[:2], 1, -1, 1)
        whole = whole.reshape(*whole.shape[:3], -1)
        np.testing.assert_array_equal(whole.any(-1), whole.all(-1), err_msg=axis)
        # A stack's rigid motion can carry the slice out of every pose.
        assert whole[0, 0].any() or axis == "rigid_motion", axis
        assert not bad[0, 1].any() and not bad[1].any(), axis


REFUSED = [
    ("rigid_motion", {"max_rotation": -0.5}, "got translation 8.0, rotation -0.5"),
    ("rigid_motion", {"max_translation": 1.0, "max_translation_px": 3.0}, "pass one"),
    ("pulsatile_motion", {"n_phase_bins": 0}, "pulsatile_motion: n_phase_bins must be >= 1; got 0"),
    ("pulsatile_motion", {"max_amplitude_px": -1}, "max_amplitude_px must be >= 0; got -1"),
    ("pulsatile_motion", {"tr_s": 0.0}, "tr_s must be > 0"),
    ("respiratory_motion", {"si_axis": "pe"}, "must be distinct; both"),
    ("respiratory_motion", {"n_states": 1}, "n_states must be an int >= 2; got 1"),
    ("local_intermittent_motion", {"max_block_fraction": 0.0}, r"must be in \(0, 1\]"),
    ("gradient_scaling_drift", {"n_states": 0}, "n_states >= 1; got 0.02, 0.5, 0"),
    ("gradient_scaling_drift", {"n_states": 61}, r"n_shots must be in \[1, 60\], got 61"),
    ("mechanical_vibration", {"tr_s": 0.0}, "tr_s > 0"),
]


@pytest.mark.parametrize(("axis", "options", "text"), REFUSED)
def test_option_refusals(axis, options, text):
    for mode in GEOMS:
        with pytest.raises(ValueError, match=text):
            _volume(axis, X, GEOMS[mode], options=options)


def test_the_limits_of_rigid_motion_are_read_after_theta_zero_as_the_owners():
    options = {"max_rotation": -0.5}
    np.testing.assert_array_equal(_volume("rigid_motion", X, GEOMS["vol"], 0.0, options), X)


def test_the_vibration_axis_is_one_of_the_mode():
    with pytest.raises(ValueError, match=r"\('pe', 'ro'\) in multislice_2d, got 'kz'"):
        _volume("mechanical_vibration", X, GEOMS["ms"], options={"axis": "kz"})
    y = _volume("mechanical_vibration", X, GEOMS["vol"], options={"axis": "kz"})
    assert _relmax(y, X) > 1e-3


@pytest.mark.parametrize("mode", GEOMS)
def test_the_start_of_the_heartbeat_covers_the_whole_cycle(mode):
    """Without a beat every line has the start's bin of four, whose pulse is the sine of its centre:
    the same in the first two quarters, the opposite in the last two."""
    options = {"base_freq_hz": 0.0, "n_phase_bins": 4}
    a, b, c, d = (
        _volume(
            "pulsatile_motion", X, GEOMS[mode], options=options, draws={"phase0": np.array([u])}
        )
        for u in (0.1, 0.4, 0.6, 0.9)
    )
    _same(b, a)
    _same(d, c)
    assert _relmax(c, a) > 1e-2


@pytest.mark.parametrize("mode", ["seq", "vol"])
@pytest.mark.parametrize(
    # pulsatile_motion: the owner's start covers 1 rad of the cycle, native's all of it.
    "axis",
    [a for a in AXES if a not in ("translation_drift", "sudden_motion", "pulsatile_motion")],
)
def test_native_draws_match_the_owners_in_distribution(axis, mode):
    stats = pytest.importorskip("scipy.stats")
    gen = _generator_module()
    own, rust = [], []
    for seed in range(120):
        y = gen.owner(axis, X, THETA, seed, GEOMS[mode], {})
        # Rounded: a region outside the moving lines leaves FFT rounding only, and that differs.
        own.append(round(float(np.linalg.norm(y - X)), 3))
        mine = _volume(axis, X, GEOMS[mode], seed=seed)
        rust.append(round(float(np.linalg.norm(mine - X)), 3))
    assert stats.ks_2samp(own, rust).pvalue > 1e-3, (np.mean(own), np.mean(rust))
