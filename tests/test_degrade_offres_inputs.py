"""``offres_blur_noncartesian``'s tensor inputs (``b0_map_hz``, ``trajectory``,
``readout_times_s``) against the torch owner's outputs, frozen in
``degrade_offres_inputs_golden.npz``. The change ``out - x`` is bounded as in
``test_degrade_offres.py``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")
AXIS = "offres_blur_noncartesian"
Z = np.load(Path(__file__).parent / "goldens" / "degrade_offres_inputs_golden.npz")
OFFRES_RTOL = 2e-3
MASTER = 20261221
X = Z["x"]
TRAJ = {"trajectory": Z["trajectory"], "readout_times_s": Z["readout_times_s"]}
SPS = {"samples_per_spoke": 16}
CASES = {
    "shared": ({}, {"b0_map_hz": Z["map_shared"]}),
    "coil": ({}, {"b0_map_hz": Z["map_coil"]}),
    "traj": (SPS, TRAJ),
    "traj_map": (SPS, {**TRAJ, "b0_map_hz": Z["map_shared"]}),
}


def degrade(x, theta, opts=None, inputs=None, **kw):
    out = np.empty_like(x)
    native.degrade_into(
        "physics_registry", AXIS, x, out, theta, MASTER, options=opts or None, inputs=inputs, **kw
    )
    return out


def check(out, x, want):
    change = np.abs(want - x).max()
    assert change > 0
    assert np.abs(out - want).max() <= OFFRES_RTOL * change


@pytest.mark.parametrize("theta", [0.37, 1.0])
@pytest.mark.parametrize("name", CASES)
def test_matches_the_owner(name, theta):
    opts, inputs = CASES[name]
    # A given map draws nothing, so no draw is injected.
    draws = None if "b0_map_hz" in inputs else {"rand": Z["rand"]}
    check(degrade(X, theta, opts, inputs, draws=draws), X, Z[f"out__{name}__{theta}"])


@pytest.mark.parametrize("theta", [0.37, 1.0])
def test_per_slice_multislice_matches_the_owner(theta):
    x = Z["ms_x"]
    check(degrade(x, theta, inputs={"b0_map_hz": Z["ms_map"]}), x, Z[f"ms_out__{theta}"])


@pytest.mark.parametrize("name", CASES)
def test_theta_zero_is_the_input(name):
    opts, inputs = CASES[name]
    assert degrade(X, 0.0, opts, inputs).tobytes() == X.tobytes()


def test_none_inputs_are_the_defaults():
    none = {"b0_map_hz": None, "trajectory": None, "readout_times_s": None}
    assert np.array_equal(degrade(X, 0.6, inputs=none), degrade(X, 0.6))


def test_the_given_readout_does_not_depend_on_the_thread_count():
    opts, inputs = CASES["traj"]
    one = degrade(X, 0.6, opts, inputs, threads=1)
    assert np.array_equal(one, degrade(X, 0.6, opts, inputs, threads=4))


H, W = X.shape[2:]
BAD_MAPS = [
    (np.zeros((1, 1, H, W), np.float32), "no positive peak"),
    (np.full((1, 1, H, W), np.nan, np.float32), "no positive peak"),
    (np.ones((H, W), np.float32), r"must be \(B\|1, 1\|C"),
    (np.ones((3, 1, H, W), np.float32), r"must be \(B\|1, 1\|C"),
]
T = TRAJ["trajectory"]
TIMES = TRAJ["readout_times_s"]
BAD_READOUTS = [
    ({}, {"readout_times_s": TIMES}, "accompanies a supplied trajectory"),
    ({}, {"trajectory": T}, "needs readout_times_s"),
    ({"n_spokes": 4}, TRAJ, "needs readout_times_s"),
    ({"t_ro_ms": 3.0}, TRAJ, "span of readout_times_s"),
    (SPS, {**TRAJ, "readout_times_s": TIMES[:-1]}, r"must be \[2, N\]"),
    ({"samples_per_spoke": 15}, TRAJ, "not a whole number"),
    (SPS, {**TRAJ, "readout_times_s": np.zeros_like(TIMES)}, "positive duration"),
    (SPS, {**TRAJ, "readout_times_s": TIMES * np.nan}, "must be finite"),
    (SPS, {**TRAJ, "trajectory": T * 2}, r"not a finite angle in \[-pi, pi\]"),
]


@pytest.mark.parametrize("bad, match", BAD_MAPS)
@pytest.mark.parametrize("theta", [0.0, 0.6])
def test_a_bad_map_raises(bad, match, theta):
    with pytest.raises(ValueError, match=match):
        degrade(X, theta, inputs={"b0_map_hz": bad})


@pytest.mark.parametrize("opts, inputs, match", BAD_READOUTS)
def test_a_bad_readout_raises(opts, inputs, match):
    with pytest.raises(ValueError, match=match):
        degrade(X, 0.6, opts, inputs)


def test_an_unknown_input_raises():
    with pytest.raises(TypeError, match="takes no input"):
        degrade(X, 0.6, inputs={"b0_map": Z["map_shared"]})
