"""3-D ``fov_foldover``, ``tse_t2_blur``, ``t1_shot_blur`` and ``cs_recon_artifacts`` against the
owner's torch outputs (``gen_degrade_volume_image_golden.py``). CS takes the owner's recorded mask;
native draws are checked for what the mask keeps. A real input's blur and CS output is ``|y|``, as
every volume axis; the fold keeps the owner's sign."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")

GOLD = np.load(Path(__file__).parent / "goldens" / "degrade_volume_image_golden.npz")
SEED = int(GOLD["seed"])
OPTIONS = ast.literal_eval(str(GOLD["options"]))
CS = "cs_recon_artifacts"
# The ISTA iterations feed two FFT libraries' rounding back.
TOL = {CS: 2e-6}


def _vol(order="linear"):
    return {"mode": "volume_3d", "line_order": order}


def _run(axis, x, theta, options=None, draws=None, order="linear"):
    out = np.empty_like(x)
    nat.degrade_volume_into(axis, x, out, theta, SEED, _vol(order), options or None, draws)
    return out


def _relmax(a, b):
    return float(np.abs(a - b).max()) / max(float(np.abs(b).max()), 1e-30)


@pytest.mark.parametrize("key", [str(k) for k in GOLD["cases"]])
def test_the_owners_volume_output(key):
    axis, sid, i, theta, dtype = key.split("|")
    options, order = OPTIONS[axis][int(i)]
    x = GOLD[f"x_{sid}"]
    want = GOLD[f"y|{key}"]
    if dtype == "real":
        x = x.real.copy()
        want = np.abs(want) if np.iscomplexobj(want) else want
    draws = {"lines": GOLD[f"d|{key}|lines"]} if axis == CS else None
    got = _run(axis, x, float(theta), options, draws, order)
    assert got.dtype == x.dtype
    assert _relmax(got, want) <= TOL.get(axis, 1e-6)


def _noise(shape):
    rng = np.random.default_rng(1)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def test_native_cs_shares_one_mask_and_keeps_one_in_r():
    """With no threshold ISTA stays at the zero-filled image, so the mask shows in k-space."""
    x = _noise((2, 2, 8, 24, 10))
    y = _run(CS, x, 1.0, {"lambda_max": 0.0, "iterations": 1})
    k = np.fft.fftn(y, axes=(2, 3, 4))
    kept = (np.abs(k).max(axis=-1) > 1e-2).reshape(4, 8, 24)
    assert (kept == kept[0]).all()
    assert int(kept[0].sum()) == round(8 * 24 / 6)


@pytest.mark.parametrize("axis", sorted(OPTIONS))
def test_a_sample_does_not_depend_on_the_batch(axis):
    x = _noise((2, 2, 6, 12, 8))
    one = _run(axis, x[:1].copy(), 0.8)
    assert _relmax(_run(axis, x, 0.8)[:1], one) <= 1e-6


@pytest.mark.parametrize("axis", sorted(OPTIONS))
def test_theta_zero_is_the_identity(axis):
    x = _noise((1, 2, 5, 8, 7))
    np.testing.assert_array_equal(_run(axis, x, 0.0), x)


@pytest.mark.parametrize(
    ("axis", "options", "match"),
    [
        ("fov_foldover", {"axes": "kz"}, "axes must be one of"),
        ("tse_t2_blur", {"etl": 1}, "etl must be an integer"),
        ("tse_t2_blur", {"order": "spiral"}, "order must be one of"),
        ("t1_shot_blur", {"fa_deg": 90.0}, "fa_deg"),
        (CS, {"iterations": 0}, "iterations"),
        (CS, {"alpha": -1.0}, "alpha must be >= 0"),
    ],
)
def test_the_owners_refusals(axis, options, match):
    with pytest.raises(ValueError, match=match):
        _run(axis, _noise((1, 1, 4, 6, 6)), 0.5, options)


@pytest.mark.parametrize(("shape", "theta"), [((1, 2, 5, 8, 7), 0.0), ((1, 2, 1, 8, 7), 0.6)])
def test_a_fold_of_nothing_keeps_the_sign_of_a_real_volume(shape, theta):
    x = _noise(shape).real.copy()
    np.testing.assert_array_equal(_run("fov_foldover", x, theta, {"axes": "slice"}), x)
