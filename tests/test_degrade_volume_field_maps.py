"""The field and geometry volume axes (``b0``, ``b0_geometric_distortion``, ``bias``,
``susceptibility``, ``coil_miscal``, ``geometric_warp``, ``gradient_nonlinearity``,
``magic_angle``, ``concomitant_phase``) against the owner's torch outputs on the owner's own draws:
the recorded ones (``gen_degrade_volume_field_maps_golden.py``), and where spectraMR is installed a
wider sweep of shapes, strengths and real input. Native draws are compared in distribution."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")

HERE = Path(__file__).parent / "goldens"
_spec = importlib.util.spec_from_file_location(
    "field_maps_owner", HERE / "gen_degrade_volume_field_maps_golden.py"
)
own = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(own)
GOLD = np.load(HERE / "degrade_volume_field_maps_golden.npz")
GOLD_SEED = int(GOLD["seed"])
AXES = sorted(own.CASES)
# The warps amplify float32 rounding of a position by the image's gradient, more on a longer axis.
WARPS = ("b0_geometric_distortion", "geometric_warp", "gradient_nonlinearity")
TOL = dict.fromkeys(AXES, 2e-6) | dict.fromkeys(WARPS, 2e-5) | {"susceptibility": 5e-6}
SHAPES = [
    (2, 3, 7, 24, 20),
    (1, 1, 1, 17, 13),
    (2, 1, 6, 9, 33),
    (1, 2, 40, 36, 18),
    (1, 1, 2, 1, 8),
]


def _run(axis, x, theta, geom, options=None, draws=None, inputs=None, seed=GOLD_SEED):
    out = np.empty_like(x)
    nat.degrade_volume_into(axis, x, out, theta, seed, geom, options or None, draws, inputs)
    return out


def _theirs(*args, **inputs):
    """The owner's torch result and draws; a skip where there is no torch owner to compare with."""
    pytest.importorskip("spectramr")
    try:
        return own.owner(*args, **inputs)
    except own.DelegatedError as e:
        pytest.skip(str(e))


def _relmax(a, b):
    return float(np.abs(a - b).max()) / max(float(np.abs(b).max()), 1e-30)


@pytest.mark.parametrize("key", [str(k) for k in GOLD["cases"]])
def test_the_owners_recorded_output(key):
    axis, i, sid, theta = key.split("|")
    options, geom = own.CASES[axis][int(i)]
    head = f"d|{key}|"
    draws = {k[len(head) :]: GOLD[k] for k in GOLD.files if k.startswith(head)}
    got = _run(axis, GOLD[f"x_{sid}"], float(theta), geom, options, draws)
    assert _relmax(got, GOLD[f"y|{key}"]) <= TOL[axis]


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("axis", AXES)
def test_the_live_owner(axis, shape):
    x = own.image(shape, seed=sum(shape))
    worst = 0.0
    for options, geom in own.CASES[axis]:
        for theta in (0.0, 0.5, 1.0):
            want, draws = _theirs(axis, x, theta, geom, options)
            got = _run(axis, x, theta, geom, options, draws)
            worst = max(worst, _relmax(got, want))
        r = x.real.copy()
        want, draws = _theirs(axis, r, 1.0, geom, options)
        got = _run(axis, r, 1.0, geom, options, draws)
        assert got.dtype == np.float32
        worst = max(worst, _relmax(got, np.abs(want)))
    print(f"{axis} {shape}: {worst:.1e}")
    assert worst <= TOL[axis]


def test_a_foreground_mask_bounds_the_collagen():
    shape = (2, 2, 6, 16, 14)
    x = own.image(shape)
    for mask_shape in ((2, 1, 6, 16, 14), (1, 6, 16, 14)):
        mask = np.zeros(mask_shape, np.float32)
        mask[..., 4:12, 3:9] = 0.5
        options = {"collagen_fraction": 0.9}
        y = _run("magic_angle", x, 1.0, own.VOL, options, None, {"foreground_mask": mask})
        gain = np.abs(y) / np.abs(x)
        outside = np.broadcast_to(mask == 0, shape)
        np.testing.assert_array_equal(y[outside], x[outside])
        assert gain.max() > 1.01
    with pytest.raises(ValueError, match=r"foreground_mask must be \[B\|1, 1, D, H, W\]"):
        bad = {"foreground_mask": np.ones((3, 6, 16, 14), np.float32)}
        _run("magic_angle", x, 1.0, own.VOL, None, None, bad)


@pytest.mark.parametrize("mask_shape", [(2, 1, 6, 16, 14), (1, 6, 16, 14)], ids=str)
def test_a_foreground_mask_is_the_live_owners(mask_shape):
    x = own.image((2, 2, 6, 16, 14))
    mask = np.zeros(mask_shape, np.float32)
    mask[..., 4:12, 3:9] = 0.5
    options, inputs = {"collagen_fraction": 0.9}, {"foreground_mask": mask}
    want, draws = _theirs("magic_angle", x, 1.0, own.VOL, options, **inputs)
    got = _run("magic_angle", x, 1.0, own.VOL, options, draws, inputs)
    assert _relmax(got, want) <= TOL["magic_angle"]


@pytest.mark.parametrize("axis", [a for a in AXES if a != "concomitant_phase"])
def test_native_draws_follow_the_owners_distribution(axis):
    stats = pytest.importorskip("scipy.stats")
    x = own.image((8, 1, 5, 16, 12))
    size = np.abs(x).mean()

    def effect(y):
        return np.abs(y - x).mean(axis=(1, 2, 3, 4)) / size

    seeds, kept = range(12), own.SEED
    try:
        theirs = []
        for s in seeds:
            own.SEED = s
            theirs.append(effect(_theirs(axis, x, 1.0, own.VOL)[0]))
    finally:
        own.SEED = kept
    ours = [effect(_run(axis, x, 1.0, own.VOL, seed=s)) for s in seeds]
    assert stats.ks_2samp(np.ravel(theirs), np.ravel(ours)).pvalue > 1e-3


@pytest.mark.parametrize("axis", AXES)
def test_theta_zero_is_the_identity_and_a_sample_ignores_its_batch(axis):
    x = own.image((2, 2, 5, 12, 9))
    np.testing.assert_array_equal(_run(axis, x, 0.0, own.MS_MM), x)
    both = _run(axis, x, 0.8, own.MS_MM)
    assert not np.array_equal(both, x)
    assert _relmax(both[:1], _run(axis, x[:1].copy(), 0.8, own.MS_MM)) <= 1e-6


@pytest.mark.parametrize("axis", AXES)
def test_a_single_voxel_runs(axis):
    x = np.full((1, 1, 1, 1, 1), 1 + 1j, np.complex64)
    for geom in (own.MS_MM, own.VOL_MM):
        assert np.isfinite(_run(axis, x, 1.0, geom)).all()


REFUSED = [
    ("b0", {"strength": 0.5, "max_strength": 2.0}, own.VOL, "max_strength"),
    ("b0_geometric_distortion", {"sequence": "epi"}, own.VOL, "spin-warp shift only; got 'epi'"),
    ("b0_geometric_distortion", {"dwell_time": 0.0}, own.VOL, r"dwell_time must be > 0 s; got 0\.0"),
    ("geometric_warp", {"n_modes": 0}, own.VOL, "n_modes must be >= 1; got 0"),
    ("geometric_warp", {"max_amplitude_px": -1.0}, own.VOL, r"must be >= 0; got -1\.0"),
    ("gradient_nonlinearity", {"severity": 1e-4}, own.MS, "severity= override is 2-D only"),
    ("magic_angle", {"collagen_fraction": 0.0}, own.MS, r"must be in \(0, 1\]; got 0\.0"),
    ("concomitant_phase", {}, own.VOL, "in volume_3d needs geometry.voxel_mm"),
    ("concomitant_phase", {"b0_T": 0.0}, own.VOL_MM, r"must be > 0 T, got 0\.0"),
    ("concomitant_phase", {}, {**own.VOL_MM, "b0_axis": "pe"}, "'slice' only, got 'pe'"),
]  # fmt: skip


@pytest.mark.parametrize(("axis", "options", "geom", "match"), REFUSED)
def test_the_owners_refusals(axis, options, geom, match):
    x = own.image((1, 1, 4, 8, 8))
    with pytest.raises(ValueError, match=match) as ours:
        _run(axis, x, 0.5, geom, options)
    if importlib.util.find_spec("spectramr"):
        with pytest.raises(ValueError, match=match) as theirs:
            _theirs(axis, x, 0.5, geom, options)
        assert str(ours.value) == str(theirs.value)


def test_a_tissue_without_collagen_is_the_identity():
    x = own.image((1, 1, 4, 8, 8))
    options = {"tissue_class": "brain", "collagen_fraction": 7.0}
    np.testing.assert_array_equal(_run("magic_angle", x, 1.0, own.VOL, options), x)


def test_every_field_axis_is_in_the_volume_table():
    ported, unported = nat.degrade_volume_table()
    assert set(AXES) <= set(ported) and not set(AXES) & set(unported)
    assert "slice_pve" in unported
    with pytest.raises(ValueError, match="no volume realisation"):
        _run("slice_pve", own.image((1, 1, 2, 4, 4)), 0.5, own.VOL)
