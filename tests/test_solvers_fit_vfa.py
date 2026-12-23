"""``t1_vfa`` and ``t1_vfa_lm`` against NumPy and SciPy in float64, on the host and, where there is
one, the device."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from test_solvers_fit_lm import FA, TR, complex_noise, spgr, vfa
from test_solvers_fit_lm import solve as shared_solve

solve = shared_solve
optimize = pytest.importorskip("scipy.optimize")


@pytest.mark.parametrize("name", ["t1_vfa", "t1_vfa_lm"])
def test_planted_t1_is_recovered_with_b1(solve, name):
    y, truth, b1 = vfa(500, 0.0)
    r = solve(name, y, {"flip_angle": FA, "b1": b1}, tr=TR)
    assert (r["valid"] == 1).all()
    assert np.abs(r["t1"][0] / truth["t1"] - 1).max() <= 2e-4
    assert np.abs(r["m0"][0] / truth["m0"] - 1).max() <= 2e-4
    without = solve(name, y, {"flip_angle": FA}, tr=TR)
    assert np.nanmedian(np.abs(without["t1"][0] / truth["t1"] - 1)) > 0.1


def test_t1_vfa_is_the_despot1_line(solve):
    y, _, b1 = vfa(200, 1.0, seed=1)
    r = solve("t1_vfa", y, {"flip_angle": FA, "b1": b1}, tr=TR)
    assert (r["valid"] == 1).all()
    for v in range(200):
        a = np.radians(FA.astype(np.float64)) * float(b1[0, v])
        s = y[:, 0, v].astype(np.float64)
        slope, _ = np.polyfit(s / np.tan(a), s / np.sin(a), 1)
        assert abs(r["t1"][0, v] / (-TR / np.log(slope)) - 1) <= 1e-5, v


def test_t1_vfa_lm_is_scipy_least_squares(solve):
    y, truth, b1 = vfa(200, 1.0, seed=2)
    r = solve("t1_vfa_lm", y, {"flip_angle": FA, "b1": b1}, tr=TR, variance=True)
    assert (r["valid"] == 1).all()
    for v in range(200):

        def res(p, v=v):
            return spgr(FA, 1 / p[1], p[0], float(b1[0, v]))[:, 0] - y[:, 0, v]

        start = [truth["m0"][v], 1 / truth["t1"][v]]
        fit = optimize.least_squares(res, start, x_scale="jac", xtol=1e-12, ftol=1e-12)
        cov = np.linalg.inv(fit.jac.T @ fit.jac) * (2 * fit.cost / (len(FA) - 2))
        assert abs(r["t1"][0, v] * fit.x[1] - 1) <= 1e-4, v
        assert abs(r["m0"][0, v] / fit.x[0] - 1) <= 1e-4, v
        assert abs(r["t1_var"][0, v] / (cov[1, 1] / fit.x[1] ** 4) - 1) <= 2e-2, v


@pytest.mark.parametrize("name", ["t1_vfa", "t1_vfa_lm"])
def test_t1_validity_keeps_signal_and_rejects_noise(solve, name):
    for t1 in (300.0, 1000.0, 2500.0):
        y, _, b1 = vfa(4000, 0.5, seed=3, t1=(t1, t1))
        r = solve(name, y.reshape(5, 40, 100), {"flip_angle": FA, "b1": b1.reshape(40, 100)}, tr=TR)
        ok = r["valid"].ravel() == 1
        assert ok.mean() >= 0.99, (t1, ok.mean())
        assert abs(np.median(r["t1"].ravel()[ok]) / t1 - 1) <= 0.02, (t1, np.median(r["t1"]))
    noise = np.abs(complex_noise(np.random.default_rng(4), (5, 100, 200), 1.0))
    r = solve(name, noise, {"flip_angle": FA}, tr=TR)
    assert r["valid"].mean() <= 0.07, r["valid"].mean()


@pytest.mark.parametrize("name", ["t1_vfa", "t1_vfa_lm"])
def test_t1_does_not_depend_on_the_scale(solve, name):
    y, _, b1 = vfa(300, 1.0, seed=5)
    a, *others = (solve(name, y * s, {"flip_angle": FA, "b1": b1}, tr=TR) for s in (1.0, 1e-6, 1e6))
    for b in others:
        assert (a["valid"] == b["valid"]).all()
        assert np.allclose(a["t1"], b["t1"], rtol=1e-4)


@pytest.mark.parametrize("name", ["t1_vfa", "t1_vfa_lm"])
def test_noise_about_a_long_t1_is_not_cut(solve, name):
    y, _, b1 = vfa(20000, 1.0, seed=6, t1=(8000.0, 8000.0))
    r = solve(name, y.reshape(5, 100, 200), {"flip_angle": FA, "b1": b1.reshape(100, 200)}, tr=TR)
    assert (r["valid"] == 1).mean() >= 0.95, (r["valid"] == 1).mean()
    ok = r["valid"] == 1
    assert abs(np.median(r["r1"][ok]) * 8000 - 1) <= 0.03, np.median(r["r1"][ok]) * 8000
    assert np.isinf(r["t1"][ok & (r["r1"] <= 0)]).all()
    assert np.allclose(r["t1"][ok & (r["r1"] > 0)] * r["r1"][ok & (r["r1"] > 0)], 1, rtol=1e-6)


def test_two_angles_have_no_variance(solve):
    y = spgr(np.array([3.0, 17.0], np.float32), np.array([1200.0]), 1000.0)
    y = np.abs(y * np.ones((1, 100)) + complex_noise(np.random.default_rng(1), (2, 100), 1.0))
    fa = np.array([3.0, 17.0], np.float32)
    r = solve("t1_vfa_lm", y[:, None], {"flip_angle": fa}, tr=TR, variance=True)
    ok = r["valid"][0] == 1
    assert ok.mean() > 0.9
    for name in ("t1_var", "m0_var", "r1_var"):
        assert np.isnan(r[name][0, ok]).all(), name
