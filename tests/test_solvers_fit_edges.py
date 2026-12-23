"""Voxels a fit cannot determine are NaN or ``valid = 0``, never a number: the voxelwise solvers on
planted series, on the host and, where there is one, the device."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from spectramr_io import gpu, solvers

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() and gpu.available() else [])
TI = np.array([50, 200, 400, 800, 1500, 3000], np.float32)
TE = np.array([10, 20, 30, 40], np.float32)


@pytest.fixture(params=DEVICES)
def solve(request):
    def run(name, values, arrays, **kw):
        """Solve the series ``(E, ...pixels)`` as one image; the outputs on the host."""
        y = torch.as_tensor(np.asarray(values), dtype=torch.complex64)
        y = y.reshape(len(y), 1, -1) if y.ndim < 3 else y
        a = {k: torch.as_tensor(np.asarray(v)).to(request.param) for k, v in arrays.items()}
        r = solvers.solve(name, y.to(request.param), arrays=a, **kw)
        out = {k: v.cpu().reshape(-1) for k, v in r.outputs.items()}
        out["status"] = r.status()
        return out

    return run


def t1_series(t1, a=100.0, b=-190.0, ti=TI):
    return a + b * np.exp(-ti / t1)


@pytest.mark.parametrize("data", ["complex", "magnitude"])
def test_a_flat_series_has_no_t1(solve, data):
    for c in (1.0, 3.3, 57.1, 100.0):
        r = solve("t1_ir", np.full(6, c), {"ti": TI}, data=data)
        assert r["valid"] == 0 and r["t1"].isnan().all(), (c, r)
    g = np.random.default_rng(1)
    noise = 0.01 * (g.standard_normal((6, 80, 80)) + 1j * g.standard_normal((6, 80, 80)))
    r = solve("t1_ir", 1 + noise if data == "complex" else np.abs(1 + noise), {"ti": TI}, data=data)
    assert r["valid"].mean() < 0.01, r["valid"].mean()


@pytest.mark.parametrize("noise", [0.01, 0.03])
@pytest.mark.parametrize("data", ["complex", "magnitude"])
def test_a_genuine_recovery_is_refused_only_at_a_bound(solve, data, noise):
    ti = np.array([50, 150, 400, 800, 1500, 3000], np.float32)
    g = np.random.default_rng(2)
    for t1 in (300.0, 1000.0, 2500.0):
        y = 1 - 1.9 * np.exp(-ti[:, None] / t1)
        y = y + noise * (g.standard_normal((6, 4000)) + 1j * g.standard_normal((6, 4000)))
        y = np.abs(y) if data == "magnitude" else y
        r = solve("t1_ir", y.reshape(6, 40, 100), {"ti": ti}, data=data)
        # Every estimate, with the bounds and the test out of the way.
        free = solve(
            "t1_ir",
            y.reshape(6, 40, 100),
            {"ti": ti},
            data=data,
            t1_max=1e6,
            significance=1.0,
        )["t1"].numpy()
        at_bound = np.mean(~(free < 4990))
        invalid = float((r["valid"] == 0).float().mean())
        assert abs(invalid - at_bound) < 0.01, (t1, invalid, at_bound)
        median = float(np.median(np.where(np.isfinite(free), free, np.inf)))
        # At 2500 ms and 3 % noise one voxel's Cramer-Rao bound is 17 %, and SciPy's fit of the
        # magnitudes has the same median bias of 3.7 %.
        limit = 0.05 if (t1, noise, data) == (2500.0, 0.03, "magnitude") else 0.03
        assert abs(median / t1 - 1) < limit, (t1, median)


@pytest.mark.parametrize("kw", [{}, {"refine": 0}, {"refine": 4}, {"refine": 8}, {"grid": 8}])
def test_a_time_constant_beyond_a_bound_is_refused_whatever_the_search(solve, kw):
    for t1 in (0.5, 8000.0):
        r = solve("t1_ir", t1_series(t1), {"ti": TI}, data="complex", **kw)
        assert r["valid"] == 0 and r["t1"].isnan().all(), (t1, r)
    r = solve("t1_ir", t1_series(700.0), {"ti": TI}, data="complex", **kw)
    assert r["valid"] == 1 and abs(float(r["t1"]) / 700 - 1) < (0.6 if kw else 1e-4), r
    te = np.array([0.3, 0.6, 0.9, 1.5], np.float32)
    r = solve("r2star_varpro", 100 * np.exp(-te / 0.2), {"te": te}, **kw)
    assert r["valid"] == 0, r


def test_look_locker_and_reversed_times(solve):
    y = t1_series(500.0)
    r = solve("t1_ir", y, {"ti": TI}, data="complex", look_locker=True)
    assert r["valid"] == 1 and abs(float(r["t1"]) - 500 * (1.9 - 1)) < 0.05
    back = solve("t1_ir", y[::-1].copy(), {"ti": TI[::-1].copy()}, data="complex")
    assert abs(float(back["t1"]) - 500) < 0.05


def test_floored_echoes_carry_no_rate(solve):
    r = solve("t2_loglin", [100, 50, 25, 0], {"te": TE})
    assert r["valid"] == 1 and abs(float(r["t2"]) - 10 / np.log(2)) < 1e-3, r
    assert solve("t2_loglin", [100, 0, 0, 0], {"te": TE})["valid"] == 0


def test_a_constant_decay_is_not_a_very_long_one(solve):
    for c in (0.1, 1.0, 3.0, 7.0, 100.0):
        r = solve("t2_loglin", [c] * 4, {"te": TE})
        assert r["valid"] == 0 and r["t2"].isnan().all(), (c, r)


def test_a_floored_adc_sample_keeps_the_value_and_clears_valid(solve):
    b = np.array([0, 200, 600, 1000], np.float32)
    s = 100 * np.exp(-b * 1e-3)
    for weights in ("none", "signal"):
        r = solve("adc_loglin", s, {"b_values": b}, weighting=weights)
        assert r["valid"] == 1 and abs(float(r["adc"]) - 1e-3) < 1e-8
    r = solve("adc_loglin", [s[0], s[1], 0, s[3]], {"b_values": b})
    assert r["valid"] == 0 and r["adc"].isfinite().all(), r


def test_an_all_zero_item_has_no_signal(solve):
    r = solve("t2_loglin", np.zeros(4), {"te": TE})
    assert r["status"] == ["no_signal"] and r["valid"] == 0


def test_velocity_wraps_at_venc_and_b0_takes_the_order_of_the_echoes(solve):
    for phase in (np.pi - 0.01, -np.pi + 0.01, np.pi + 0.01):
        y = np.array([1, np.exp(1j * phase)]).reshape(2, 1, 1, 1)
        v = solve("pc_velocity", y, {"venc": np.float32([100])}, scheme="two_point")["velocity"]
        wrapped = (phase + np.pi) % (2 * np.pi) - np.pi
        assert abs(float(v) - 100 * wrapped / np.pi) < 1e-3, (phase, v)
    with pytest.raises(ValueError, match="venc"):
        solve("pc_velocity", y, {"venc": np.float32([-100])}, scheme="two_point")
    te = np.float32([6, 4])
    y = np.exp(2j * np.pi * 50 * te / 1000).reshape(2, 1, 1, 1)
    assert abs(float(solve("b0_two_echo", y, {"te": te})["b0"]) - 50) < 1e-2


def test_matching_shows_what_compression_loses(solve):
    t = np.arange(18)
    atoms = np.stack([np.exp(-r * t) * np.exp(1j * r) for r in np.linspace(0.02, 0.6, 200)])
    a = {
        "dictionary": atoms.astype(np.complex64),
        "table": np.arange(200, dtype=np.float32)[:, None],
    }
    g = np.random.default_rng(1)
    noise = g.standard_normal(18) + 1j * g.standard_normal(18)

    def unit(v):
        return v / np.linalg.norm(v)

    x = (unit(atoms[50]) + 3 * unit(noise)).reshape(18, 1, 1)
    whole = solve("mrf_match", x, a)["match"]
    low = solve("mrf_match_svd", x, a, rank=3)["match"]
    # A rank-3 score cannot be flattered by what it never saw: the voxel's norm is unprojected.
    assert abs(float(low - whole)) < 0.01 and low < 0.8, (low, whole)
    for bad in ({"rank": 1}, {"rank": 19}, {"energy": 0.05}):
        with pytest.raises(ValueError, match="(?i)rank|singular|at least"):
            solve("mrf_match_svd", x, a, **bad)


@pytest.mark.parametrize("name", ["r2star_b0_lm", "t1_vfa", "t1_vfa_lm", "dti_wls"])
def test_a_voxel_without_signal_stays_nan(solve, name):
    fa = np.float32([3, 10, 20])
    b = np.float32([0, 1000, 1000, 1000, 1000, 1000, 1000])
    g = np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
    g[1:] /= np.linalg.norm(g[1:], axis=1, keepdims=True)
    a = np.radians(fa)
    flip = 1000 * np.sin(a) * (1 - np.exp(-0.015)) / (1 - np.exp(-0.015) * np.cos(a))
    y, arrays, kw, key = {
        "r2star_b0_lm": (100 * np.exp(-TE * 0.02), {"te": TE}, {}, "r2star"),
        "t1_vfa": (flip, {"flip_angle": fa}, {"tr": 15.0}, "t1"),
        "t1_vfa_lm": (flip, {"flip_angle": fa}, {"tr": 15.0}, "t1"),
        "dti_wls": (100 * np.exp(-b * 1e-3), {"b_values": b, "directions": g}, {}, "md"),
    }[name]
    r = solve(name, np.stack([y, 0 * y], 1), arrays, **kw)
    assert r["valid"].tolist() == [1, 0], (name, r)
    assert r[key][0].isfinite() and r[key][1].isnan(), (name, r[key])
    assert r["residual"][1].isnan(), (name, r["residual"])
