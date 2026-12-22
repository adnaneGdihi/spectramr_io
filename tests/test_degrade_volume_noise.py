"""The noise family's volume realisations against frozen outputs of the torch kernels
(``goldens/gen_degrade_volume_noise_golden.py``), and against the 2-D kernels on a one-slice stack.

Given the torch kernel's draws, the two differ by FFT rounding and the order of the RMS sum.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

nat = pytest.importorskip("spectramr_io")

GOLDEN = np.load(Path(__file__).parent / "goldens" / "degrade_volume_noise_golden.npz")
CASES = sorted(k[: -len("|y")] for k in GOLDEN.files if k.endswith("|y"))
GEOMS = {
    "ms": {"mode": "multislice_2d", "voxel_mm": [3.0, 1.0, 1.0]},
    "vol": {"mode": "volume_3d", "voxel_mm": [3.0, 1.0, 1.0]},
}
AXES = ("complex_gaussian", "rician", "emi", "resolution_snr", "spike")
RTOL = 5e-6


def _run(axis, x, theta, geom, draws=None, seed=5):
    out = np.empty_like(x)
    nat._native.degrade_volume_into(axis, x, out, theta, seed, geom, None, draws, None)
    return out


def _relmax(a, b):
    return float(np.abs(a - b).max()) / max(float(np.abs(b).max()), 1e-30)


@pytest.mark.parametrize("case", CASES)
def test_matches_the_torch_kernel_given_its_draws(case):
    axis, mode, src, theta = case.split("|")
    x, want = GOLDEN[src], GOLDEN[f"{case}|y"]
    prefix = f"{case}|draw|"
    draws = {k[len(prefix) :]: GOLDEN[k] for k in GOLDEN.files if k.startswith(prefix)}
    got = _run(axis, x, float(theta), GEOMS[mode], draws or None)
    # The torch kernels keep their own domain: real rician output for complex input, complex
    # output for real input elsewhere; the volume call keeps the input's dtype.
    if np.isrealobj(x) or np.isrealobj(want):
        got, want = np.abs(got), np.abs(want)
    assert _relmax(got, want) <= RTOL, case


def test_the_golden_covers_every_axis_and_mode():
    seen = {tuple(c.split("|")[:2]) for c in CASES}
    assert seen == {(a, m) for a in AXES for m in GEOMS if (a, m) != ("spike", "ms")}


@pytest.mark.parametrize("axis", [a for a in AXES if a != "spike"])
@pytest.mark.parametrize("theta", [0.0, 0.7])
def test_a_one_slice_stack_reproduces_the_2d_kernel_with_native_draws(axis, theta):
    x = GOLDEN["x"][:, :, :1].copy()
    flat = x[:, :, 0].copy()
    want = np.empty_like(flat)
    nat._native.degrade_into("physics_registry", axis, flat, want, theta, 5)
    assert _relmax(_run(axis, x, theta, GEOMS["ms"])[:, :, 0], want) <= RTOL


@pytest.mark.parametrize("axis", AXES)
def test_native_draws_are_seeded_and_change_the_input(axis):
    x = GOLDEN["x"].copy()
    a = _run(axis, x, 1.0, GEOMS["vol"])
    assert np.array_equal(a, _run(axis, x, 1.0, GEOMS["vol"]))
    assert not np.array_equal(a, _run(axis, x, 1.0, GEOMS["vol"], seed=6))
    assert np.array_equal(x, GOLDEN["x"])


def test_the_statistic_is_the_whole_subjects():
    """A bright slice raises the noise of every slice of its subject, and of no other subject."""
    x = GOLDEN["x"].copy()
    bright = x.copy()
    bright[0, :, 0] *= 50
    noise = _run("complex_gaussian", x, 0.5, GEOMS["vol"]) - x
    louder = _run("complex_gaussian", bright, 0.5, GEOMS["vol"]) - bright
    assert np.abs(louder[0, :, 2]).mean() > 3 * np.abs(noise[0, :, 2]).mean()
    assert np.allclose(louder[1], noise[1], atol=1e-6)


def test_multislice_spike_is_refused_with_the_reason():
    with pytest.raises(ValueError, match="2-D axis on each slice"):
        _run("spike", GOLDEN["x"].copy(), 0.5, GEOMS["ms"])
