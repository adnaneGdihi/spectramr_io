"""The 3-D k-space mask and window axes against the owner's torch outputs
(``gen_degrade_volume_kspace_golden.py``). Random axes take the owner's recorded draws; native
draws are checked for what the masks keep."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")

GOLD = np.load(Path(__file__).parent / "goldens" / "degrade_volume_kspace_golden.npz")
SEED = int(GOLD["seed"])
OPTIONS = ast.literal_eval(str(GOLD["options"]))
VOL = {"mode": "volume_3d"}
RANDOM = ["cartesian_undersamp", "vd_cartesian", "vd_undersamp"]


def _run(axis, x, theta, options=None, draws=None):
    out = np.empty_like(x)
    nat.degrade_volume_into(axis, x, out, theta, SEED, VOL, options or None, draws)
    return out


def _relmax(a, b):
    return float(np.abs(a - b).max()) / max(float(np.abs(b).max()), 1e-30)


@pytest.mark.parametrize("key", [str(k) for k in GOLD["cases"]])
def test_the_owners_volume_output(key):
    axis, sid, i, theta = key.split("|")
    prefix = f"d|{key}|"
    draws = {k[len(prefix) :]: GOLD[k] for k in GOLD.files if k.startswith(prefix)}
    got = _run(axis, GOLD[f"x_{sid}"], float(theta), OPTIONS[axis][int(i)], draws or None)
    assert _relmax(got, GOLD[f"y|{key}"]) <= 1e-6


def _kept(axis, x, theta, options=None):
    """``[B, D, H, W]`` mask of the k-space samples a native call keeps."""
    y = _run(axis, x, theta, options)
    k = np.fft.fftshift(
        np.fft.fftn(np.fft.ifftshift(y, axes=(2, 3, 4)), axes=(2, 3, 4)), axes=(2, 3, 4)
    )
    return np.abs(k).max(axis=1) > 1e-2


def _noise(shape):
    rng = np.random.default_rng(1)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


@pytest.mark.parametrize("axis", ["cartesian_undersamp", "vd_cartesian"])
def test_native_lines_keep_the_owners_count_per_sample(axis):
    m = _kept(axis, _noise((2, 2, 8, 24, 10)), 1.0)
    lines = m.all(axis=-1)
    np.testing.assert_array_equal(lines, m.any(axis=-1))
    assert list(lines.sum(axis=(1, 2))) == [round(8 * 24 / 8)] * 2
    assert lines[:, 4, 12].all()
    assert (lines[0] != lines[1]).any()


def test_native_points_keep_one_in_r_and_the_dc_block():
    m = _kept("vd_undersamp", _noise((2, 1, 12, 24, 20)), 1.0, {"R_max": 4.0})
    np.testing.assert_allclose(m.mean(axis=(1, 2, 3)), 0.25, rtol=0.15)
    assert m[:, 4:9, 10:15, 8:13].all()
    assert (m[0] != m[1]).any()


@pytest.mark.parametrize("axis", [*RANDOM, "eddy", "iq_ghost"])
def test_a_sample_does_not_depend_on_the_batch(axis):
    x = _noise((2, 2, 6, 10, 8))
    one = _run(axis, x[:1].copy(), 0.8)
    assert _relmax(_run(axis, x, 0.8)[:1], one) <= 1e-6


@pytest.mark.parametrize("axis", sorted(OPTIONS))
def test_theta_zero_and_a_real_input(axis):
    x = _noise((1, 2, 5, 8, 7))
    np.testing.assert_array_equal(_run(axis, x, 0.0), x)
    r = np.abs(x).astype(np.float32)
    want = np.abs(_run(axis, r.astype(np.complex64), 0.9))
    np.testing.assert_allclose(_run(axis, r, 0.9), want, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("axis", "options", "match"),
    [
        ("cartesian_undersamp", {"center_fraction": 0.0}, "center_fraction"),
        ("vd_cartesian", {"R_max": 0.5}, "R_max must be >= 1"),
        ("vd_undersamp", {"alpha": -1.0}, "alpha must be >= 0"),
        ("partial_fourier", {"axis": "pe"}, "in 3-D"),
        ("partial_fourier", {"min_fraction": 0.5}, "min_fraction"),
        ("recon_apodization", {"window": "boxcar"}, "unknown window"),
        ("zero_fill_interp", {"max_fraction": 1.0}, "max_fraction"),
    ],
)
def test_the_owners_refusals(axis, options, match):
    with pytest.raises(ValueError, match=match):
        _run(axis, _noise((1, 1, 4, 6, 6)), 0.5, options)
