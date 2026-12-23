"""``ivim_*``, ``tofts_*``, ``gamma_variate_fit`` and ``dsc_svd`` against NumPy and SciPy in
float64 with planted parameters, on the host and, where there is one, the device."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from test_solvers_fit_lm import DEVICES
from test_solvers_fit_lm import solve as shared_solve

solve = shared_solve
optimize = pytest.importorskip("scipy.optimize")

#: Measured worst voxel: the trapezoid's own error at 2 s frames against a 10 ms integral.
FINE_KTRANS, FINE_VE, FINE_VP = 1e-2, 2e-2, 1e-3
#: Against SciPy where both reach the same cost.
GAMMA_T0, GAMMA_SHAPE = 1e-3, 1e-4
B = np.array([0, 10, 20, 30, 50, 80, 120, 200, 400, 600, 800], np.float32)
T = (np.arange(60) * 2.0).astype(np.float32)


def ivim(p, b=None):
    b = B.astype(np.float64) if b is None else b
    s0, f, d, ds = p
    return s0 * (f * np.exp(-b * ds) + (1 - f) * np.exp(-b * d))


def ivim_series(n, sigma, seed=0):
    rng = np.random.default_rng(seed)
    truth = [
        rng.uniform(500, 1500, n),
        rng.uniform(0.08, 0.3, n),
        rng.uniform(0.7e-3, 1.5e-3, n),
        rng.uniform(0.02, 0.08, n),
    ]
    y = ivim([t[None] for t in truth], B.astype(np.float64)[:, None])
    y = np.abs(y + sigma * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape)))
    return y.astype(np.float32)[:, None], truth


def test_ivim_recovers_planted_parameters(solve):
    y, (s0, f, d, ds) = ivim_series(300, 0.0)
    r = solve("ivim_lm", y, {"b_values": B})
    assert (r["valid"] == 1).all(), np.unique(r["reason"])
    for name, t, tol in (("s0", s0, 1e-4), ("f", f, 1e-3), ("d", d, 1e-3), ("d_star", ds, 1e-2)):
        assert np.abs(r[name][0] / t - 1).max() <= tol, name
    seg = solve("ivim_segmented", y, {"b_values": B})
    assert (seg["valid"] == 1).all()
    # What is left of the perfusion part at b = 200 biases the line: the method's own error, 1.4 %
    # at d_star 0.02 in float64 too (the float64 test below), so d is held where it is gone.
    assert np.abs(seg["d"][0] / d - 1)[ds >= 0.035].max() <= 1e-3
    assert np.abs(seg["f"][0] / f - 1).max() <= 2e-2


def test_ivim_lm_is_scipy_least_squares(solve):
    y, (s0, f, d, ds) = ivim_series(100, 3.0, seed=1)
    r = solve("ivim_lm", y, {"b_values": B}, variance=True)
    assert (r["valid"] == 1).mean() >= 0.95
    for v in np.flatnonzero(r["valid"][0] == 1):

        def res(p, v=v):
            return ivim(p) - y[:, 0, v]

        fit = optimize.least_squares(
            res, [s0[v], f[v], d[v], ds[v]], x_scale="jac", xtol=1e-12, ftol=1e-12
        )
        ours = [r[n][0, v] for n in ("s0", "f", "d", "d_star")]
        cost = float((res(ours) ** 2).sum()) / 2
        assert cost <= fit.cost * (1 + 1e-4), v
        cov = np.linalg.inv(fit.jac.T @ fit.jac) * (2 * fit.cost / (len(B) - 4))
        assert abs(r["d_var"][0, v] / cov[2, 2] - 1) <= 0.05, v


def segmented(y, split=200.0):
    """``ivim_segmented`` in float64: ``(s0, f, d, d_star)`` of one voxel."""
    b = B.astype(np.float64)
    hi = (b >= split) & (y > 0)
    line = np.stack([np.ones(hi.sum()), -b[hi]], 1) * y[hi, None]
    d = max(np.linalg.lstsq(line, np.log(y[hi]) * y[hi], rcond=None)[0][1], 0.0)

    def amplitudes(x):
        a = np.stack([np.exp(-b * np.exp(x)), np.exp(-b * d)], 1)
        p = np.linalg.lstsq(a, y, rcond=None)[0]
        return ((a @ p - y) ** 2).sum(), p

    grid = np.linspace(np.log(5e-3), np.log(0.5), 48)
    at = grid[np.argmin([amplitudes(x)[0] for x in grid])]
    step = grid[1] - grid[0]
    best = optimize.minimize_scalar(
        lambda x: amplitudes(x)[0],
        bounds=(max(at - step, grid[0]), min(at + step, grid[-1])),
        method="bounded",
        options={"xatol": 1e-9},
    ).x
    p, q = amplitudes(best)[1]
    return p + q, p / (p + q), d, np.exp(best)


@pytest.mark.parametrize("sigma", [0.0, 3.0])
def test_ivim_segmented_is_the_segmented_fit_in_float64(solve, sigma):
    y, _ = ivim_series(200, sigma, seed=6)
    r = solve("ivim_segmented", y, {"b_values": B})
    ok = np.flatnonzero(r["valid"][0] == 1)
    assert len(ok) >= 190
    ref = np.array([segmented(y[:, 0, v].astype(np.float64)) for v in ok]).T
    for name, want, tol in zip(
        ("s0", "f", "d", "d_star"), ref, (1e-6, 1e-6, 1e-6, 1e-5), strict=True
    ):
        assert np.abs(r[name][0, ok] / want - 1).max() <= tol, name


def test_ivim_refuses_too_few_b_values(solve):
    y = np.ones((6, 4, 4), np.float32)
    with pytest.raises(ValueError, match="b_split"):
        solve("ivim_lm", y, {"b_values": np.array([0, 100, 200, 300, 400, 500], np.float32)})


# ---- Tofts ----


def parker(t):
    a, t0 = np.array([0.809, 0.330]), np.array([0.17046, 0.365])
    sigma = np.array([0.0563, 0.132])
    m = (t / 60.0)[:, None]
    gauss = (a / (sigma * np.sqrt(2 * np.pi)) * np.exp(-((m - t0) ** 2) / (2 * sigma**2))).sum(1)
    m = m[:, 0]
    return gauss + 1.050 * np.exp(-0.1685 * m) / (1 + np.exp(-38.078 * (m - 0.483)))


def tofts(p, t, cp):
    """The trapezoid convolution of gan_mri's ``extended_tofts_forward``."""
    ktrans, ve, vp = p
    kep, dt = ktrans / ve, t[1] - t[0]
    out = np.empty_like(t)
    for i in range(len(t)):
        k = np.exp(-kep * (t[i] - t[: i + 1])) * cp[: i + 1]
        out[i] = dt * (k.sum() - 0.5 * k[0] - 0.5 * k[-1])
    return ktrans * out + vp * cp


def dce(n, sigma, seed=0, vp=(0.02, 0.1)):
    rng = np.random.default_rng(seed)
    t = T.astype(np.float64)
    cp = parker(t).astype(np.float32)
    truth = np.stack(
        [rng.uniform(5e-4, 8e-3, n), rng.uniform(0.15, 0.6, n), rng.uniform(*vp, n)], 1
    )
    y = np.stack([tofts(p, t, cp.astype(np.float64)) for p in truth], 1)
    y = y + sigma * rng.standard_normal(y.shape)
    return y.astype(np.float32)[:, None], truth.T, cp


def test_tofts_recovers_planted_parameters(solve):
    y, (ktrans, ve, vp), cp = dce(200, 0.0)
    r = solve("tofts_lm", y, {"time": T, "aif": cp})
    assert (r["valid"] == 1).all(), np.unique(r["reason"])
    assert np.abs(r["ktrans"][0] / ktrans - 1).max() <= 1e-3
    assert np.abs(r["ve"][0] / ve - 1).max() <= 1e-3
    assert np.abs(r["vp"][0] - vp).max() <= 1e-3
    lin = solve("tofts_linear", y, {"time": T, "aif": cp})
    assert (lin["valid"] == 1).all()
    assert np.abs(lin["ktrans"][0] / ktrans - 1).max() <= 5e-3


@pytest.mark.parametrize("sigma", [0.0, 0.02])
def test_tofts_linear_is_the_linear_form_in_float64(solve, sigma):
    y, _, cp = dce(200, sigma, seed=6)
    r = solve("tofts_linear", y, {"time": T, "aif": cp})
    ok = np.flatnonzero(r["valid"][0] == 1)
    assert len(ok) >= 180
    a, dt = cp.astype(np.float64), float(T[1] - T[0])

    def integral(c):
        return np.concatenate([[0.0], np.cumsum(0.5 * dt * (c[1:] + c[:-1]))])

    for v in ok:
        c = y[:, 0, v].astype(np.float64)
        x = np.stack([integral(a), -integral(c), a], 1)
        both, kep, vp = np.linalg.lstsq(x, c, rcond=None)[0]
        ktrans = both - kep * vp
        for name, want in (("ktrans", ktrans), ("ve", ktrans / kep), ("vp", vp), ("kep", kep)):
            assert abs(r[name][0, v] - want) <= 1e-6 * max(abs(want), 1e-2), (name, v)


def test_tofts_lm_is_scipy_least_squares(solve):
    y, truth, cp = dce(100, 0.02, seed=1)
    r = solve("tofts_lm", y, {"time": T, "aif": cp}, variance=True)
    assert (r["valid"] == 1).mean() >= 0.9
    t, a = T.astype(np.float64), cp.astype(np.float64)
    for v in np.flatnonzero(r["valid"][0] == 1):

        def res(p, v=v):
            return tofts(p, t, a) - y[:, 0, v]

        fit = optimize.least_squares(res, truth[:, v], x_scale="jac", xtol=1e-12, ftol=1e-12)
        ours = [r[n][0, v] for n in ("ktrans", "ve", "vp")]
        assert float((res(ours) ** 2).sum()) / 2 <= fit.cost * (1 + 1e-4), v
        cov = np.linalg.inv(fit.jac.T @ fit.jac) * (2 * fit.cost / (len(T) - 3))
        assert abs(r["ktrans_var"][0, v] / cov[0, 0] - 1) <= 0.05, v


def test_tofts_without_vp(solve):
    y, (ktrans, _, _), cp = dce(100, 0.0, seed=2, vp=(0.0, 0.0))
    r = solve("tofts_lm", y, {"time": T, "aif": cp}, vp=False)
    assert (r["valid"] == 1).all()
    assert (r["vp"] == 0).all()
    assert np.abs(r["ktrans"][0] / ktrans - 1).max() <= 1e-3


def fine_dce(n, seed=0, fine=200):
    """Tofts curves integrated on a grid ``fine`` times that of the frames."""
    y, truth, cp = dce(n, 0.0, seed=seed)
    step = float(T[1] - T[0])
    t = np.arange((len(T) - 1) * fine + 1) * (step / fine)
    a = parker(t)
    ktrans, ve, vp = truth
    kep = ktrans / ve
    decay = np.exp(-kep * (step / fine))
    held = np.zeros((len(t), n))
    for i in range(1, len(t)):
        held[i] = decay * (held[i - 1] + 0.5 * step / fine * a[i - 1]) + 0.5 * step / fine * a[i]
    y = ktrans * held[::fine] + vp * a[::fine, None]
    return y.astype(np.float32)[:, None], truth, cp


@pytest.mark.parametrize("name", ["tofts_lm", "tofts_linear"])
def test_tofts_of_a_finely_integrated_curve(solve, name):
    y, (ktrans, ve, vp), cp = fine_dce(200, seed=7)
    r = solve(name, y, {"time": T, "aif": cp})
    assert (r["valid"] == 1).all(), np.unique(r["reason"]) if "reason" in r else None
    assert np.abs(r["ktrans"][0] / ktrans - 1).max() <= FINE_KTRANS
    assert np.abs(r["ve"][0] / ve - 1).max() <= FINE_VE
    assert np.abs(r["vp"][0] - vp).max() <= FINE_VP


def test_tofts_refuses_uneven_times(solve):
    time = T.copy()
    time[3] += 0.5
    with pytest.raises(ValueError, match="equal steps"):
        solve(
            "tofts_lm",
            np.zeros((60, 4, 4)),
            {"time": time, "aif": parker(T.astype(float)).astype(np.float32)},
        )


# ---- gamma variate ----


def bolus(a, t0, alpha, beta, t):
    d = np.clip(t - t0, 0, None)
    return a * d**alpha * np.exp(-d / beta)


def boluses(n, noise, seed=0):
    rng = np.random.default_rng(seed)
    t = T.astype(np.float64)[:, None]
    t0, alpha, beta = rng.uniform(8, 20, n), rng.uniform(1.5, 4, n), rng.uniform(3, 8, n)
    a = rng.uniform(5, 15, n) / (alpha * beta) ** alpha * np.exp(alpha)
    y = bolus(a, t0, alpha, beta, t)
    y = y + noise * y.max(0) * rng.standard_normal(y.shape)
    return y.astype(np.float32)[:, None], (a, t0, alpha, beta)


def test_gamma_variate_recovers_planted_parameters(solve):
    y, (a, t0, alpha, beta) = boluses(300, 0.0)
    r = solve("gamma_variate_fit", y, {"time": T})
    assert (r["valid"] == 1).all(), np.unique(r["reason"])
    assert np.abs(r["t0"][0] - t0).max() <= 0.05
    assert np.abs(r["alpha"][0] / alpha - 1).max() <= 0.01
    assert np.abs(r["beta"][0] / beta - 1).max() <= 0.01
    assert np.abs(r["amplitude"][0] / a - 1).max() <= 0.05


def test_gamma_variate_is_scipy_least_squares(solve):
    y, truth = boluses(100, 0.03, seed=1)
    r = solve("gamma_variate_fit", y, {"time": T})
    assert (r["valid"] == 1).mean() >= 0.95
    t = T.astype(np.float64)
    same = 0
    for v in np.flatnonzero(r["valid"][0] == 1):

        def res(p, v=v):
            return bolus(*p, t) - y[:, 0, v]

        start = [x[v] for x in truth]
        fit = optimize.least_squares(res, start, x_scale="jac", xtol=1e-12, ftol=1e-12)
        ours = [r[n][0, v] for n in ("amplitude", "t0", "alpha", "beta")]
        cost = float((res(ours) ** 2).sum()) / 2
        assert cost <= fit.cost * (1 + 1e-4), v
        # A lower minimum than SciPy found from the truth has other parameters.
        if cost >= fit.cost * (1 - 1e-4):
            same += 1
            assert abs(ours[1] - fit.x[1]) <= GAMMA_T0, v
            assert np.abs(np.divide(ours[2:], fit.x[2:]) - 1).max() <= GAMMA_SHAPE, v
    assert same >= 95


def test_perfusion_fits_reject_noise(solve):
    rng = np.random.default_rng(3)
    noise = rng.standard_normal((60, 40, 50)).astype(np.float32)
    cp = parker(T.astype(np.float64)).astype(np.float32)
    assert solve("tofts_lm", noise, {"time": T, "aif": cp})["valid"].mean() <= 0.01
    assert solve("gamma_variate_fit", noise, {"time": T})["valid"].mean() <= 0.01


# ---- DSC ----


def dsc_reference(c, cp, dt, threshold, circulant):
    n = len(cp)
    lags = 2 * n if circulant else n
    a = np.zeros(lags)
    a[:n] = cp
    if circulant:
        a = (np.roll(a, 1) + 4 * a + np.roll(a, -1)) / 6
    else:
        padded = np.concatenate([[0.0], a, [0.0]])
        a = (padded[:-2] + 4 * padded[1:-1] + padded[2:]) / 6
    matrix = np.stack([np.roll(a, j) for j in range(lags)], 1)
    if not circulant:
        matrix = np.tril(matrix)
    u, s, vh = np.linalg.svd(matrix * dt)
    inv = np.where(s > threshold * s[0], 1 / np.where(s > 0, s, 1), 0)
    r = vh.T @ (inv[:, None] * (u.T[:, :n] @ c))
    top = r.argmax(0)
    cbv = np.trapezoid(c, axis=0) / np.trapezoid(cp)
    lag = np.where(top < n, top, top - lags)
    return {"cbf": r.max(0), "cbv": cbv, "mtt": cbv / r.max(0), "tmax": lag * dt}


def passage(delay, n=100, seed=0, tail=0.0):
    rng = np.random.default_rng(seed)
    t = T.astype(np.float64)
    cp = bolus(1.0, 10.0, 3.0, 1.5, t)
    cp = cp + tail * cp.max() * np.clip((t - 20) / 10, 0, 1)
    cbf, mtt = rng.uniform(0.005, 0.03, n), rng.uniform(4, 10, n)
    residue = np.exp(-np.clip(t[:, None] - delay, 0, None) / mtt) * (t[:, None] >= delay)
    dt = t[1] - t[0]
    c = np.stack([np.convolve(cp, residue[:, v])[: len(t)] for v in range(n)], 1) * cbf * dt
    return c.astype(np.float32)[:, None], cp.astype(np.float32), (cbf, mtt)


@pytest.mark.parametrize("tail", [0.0, 0.3])
@pytest.mark.parametrize("circulant", [True, False])
def test_dsc_is_the_truncated_svd(solve, circulant, tail):
    c, cp, _ = passage(0.0, tail=tail)
    r = solve("dsc_svd", c, {"time": T, "aif": cp}, circulant=circulant, threshold=0.15)
    ref = dsc_reference(c[:, 0].astype(float), cp.astype(float), 2.0, 0.15, circulant)
    assert (r["valid"] == 1).all()
    for name in ("cbf", "cbv", "mtt"):
        assert np.abs(r[name][0] / ref[name] - 1).max() <= 1e-4, name
    assert np.abs(r["tmax"][0] - ref["tmax"]).max() <= 1e-6


def test_dsc_circulant_does_not_depend_on_the_delay(solve):
    early, cp, (cbf, _) = passage(0.0)
    late, _, _ = passage(10.0)
    a, b = (solve("dsc_svd", x, {"time": T, "aif": cp}) for x in (early, late))
    assert np.median(np.abs(b["cbf"] / a["cbf"] - 1)) <= 0.05
    assert np.abs(np.median(b["tmax"] - a["tmax"]) - 10.0) <= 2.0
    assert np.corrcoef(a["cbf"][0], cbf)[0, 1] >= 0.9


def test_dsc_without_a_bolus_is_not_valid(solve):
    c, cp, _ = passage(0.0, n=400)
    rng = np.random.default_rng(5)
    noise = rng.standard_normal(c.shape).astype(np.float32)
    sigma = 0.1 * np.median(c.max(0))
    mixed = np.concatenate([c + sigma * noise, sigma * noise, sigma * noise + 0.5], axis=2)
    r = solve("dsc_svd", mixed, {"time": T, "aif": cp})
    valid = r["valid"].reshape(3, 400)
    assert valid[1].mean() <= 0.01 and valid[2].mean() <= 0.01, valid[1:].mean(1)
    # A weak voxel may fail the test of 3 deviations; one of 5 or more may not.
    strong = c.max(0)[0] >= 5 * sigma
    assert strong.sum() >= 300 and valid[0][strong].all(), valid[0][strong].mean()
    off = solve("dsc_svd", mixed, {"time": T, "aif": cp}, min_snr=0.0)
    assert off["valid"].reshape(3, 400)[2].mean() >= 0.9


@pytest.mark.parametrize("device", DEVICES)
def test_a_fit_reports_its_share_of_valid_voxels(device):
    from spectramr_io import solvers

    _, cp, _ = passage(0.0)
    y, _, ca = dce(20, 0.0)
    cases = (
        ("dsc_svd", passage(0.0, n=20)[0], {"time": T, "aif": cp}, {}),
        ("tofts_lm", y, {"time": T, "aif": ca}, {}),
        ("tofts_linear", y, {"time": T, "aif": ca}, {}),
        ("amares", fids(20, 0.2), {"initial": INITIAL}, {"dt": DT}),
    )
    rng = np.random.default_rng(8)
    for name, data, arrays, kw in cases:
        noise = rng.standard_normal(data.shape).astype(np.float32)
        three = np.stack([data, 0 * data, noise.astype(data.dtype)])
        r = solvers.solve(
            name,
            torch.as_tensor(three).to(torch.complex64).to(device),
            arrays={k: torch.as_tensor(v).to(device) for k, v in arrays.items()},
            **kw,
        )
        share = r.info["valid_share"].cpu()
        assert torch.allclose(share, r.outputs["valid"].mean((-2, -1)).cpu().double()), name
        assert share[0] >= 0.9 and share[1] == 0 and share[2] <= 0.1, (name, share)
        assert r.status()[1] == "no_signal" != r.status()[0], name


def test_dsc_of_nothing_is_nan(solve):
    cp = bolus(1.0, 10.0, 3.0, 1.5, T.astype(np.float64)).astype(np.float32)
    r = solve("dsc_svd", np.zeros((60, 4, 4)), {"time": T, "aif": cp})
    assert (r["valid"] == 0).all() and np.isnan(r["cbf"]).all()


# ---- AMARES ----

DT = 5e-4
TRUE = np.array([[10.0, -120.0, 8.0, 0.3], [4.0, 35.0, 12.0, 0.3], [2.0, 150.0, 15.0, 0.3]])
INITIAL = (TRUE[:, 1:3] + [[6.0, 3.0], [-5.0, -4.0], [7.0, 5.0]]).astype(np.float32)


def fid(p, n=512):
    t = DT * np.arange(n)[:, None]
    a, f, width, phi = np.asarray(p).T
    return (a * np.exp(1j * (2 * np.pi * f * t + phi) - np.pi * width * t)).sum(1)


def fids(n, sigma, seed=0, lines=TRUE):
    rng = np.random.default_rng(seed)
    y = fid(lines)[:, None] * np.ones((1, n))
    y = y + sigma * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
    return y.astype(np.complex64)[:, None]


def test_amares_recovers_planted_lines(solve):
    r = solve("amares", fids(6, 0.0), {"initial": INITIAL}, dt=DT)
    assert (r["valid"] == 1).all(), np.unique(r["reason"])
    for j, key in enumerate(("amplitudes", "frequencies_hz", "linewidths_hz", "phases_rad")):
        assert np.abs(r[key][:, 0] - TRUE[:, j, None]).max() <= 1e-3, key


def test_amares_is_scipy_least_squares_under_ties(solve):
    ties = np.tile(np.array([-1.0, 1.0, 0.0], np.float32), (3, 4, 1))
    # One phase for all lines, and the third line 270 Hz above the first.
    ties[1, 3] = ties[2, 3] = [0, 1, 0]
    ties[2, 1] = [0, 1, 270]
    y = fids(60, 0.2, seed=1)
    r = solve("amares", y, {"initial": INITIAL, "ties": ties}, dt=DT)
    assert (r["valid"] == 1).all(), np.unique(r["reason"])
    assert (r["phases_rad"][0] == r["phases_rad"][1]).all()
    assert np.allclose(r["frequencies_hz"][2] - r["frequencies_hz"][0], 270, atol=1e-4)

    def full(x):
        a1, f1, w1, phi, a2, f2, w2, a3, w3 = x
        return [[a1, f1, w1, phi], [a2, f2, w2, phi], [a3, f1 + 270, w3, phi]]

    start = [10, -120, 8, 0.3, 4, 35, 12, 2, 15]
    for v in range(20):

        def res(x, v=v):
            d = fid(full(x)) - y[:, 0, v]
            return np.concatenate([d.real, d.imag])

        fit = optimize.least_squares(res, start, x_scale="jac", xtol=1e-12, ftol=1e-12)
        ref = np.array(full(fit.x))
        cov = np.linalg.inv(fit.jac.T @ fit.jac) * (2 * fit.cost / (1024 - 9))
        for j, key in enumerate(("amplitudes", "frequencies_hz", "linewidths_hz")):
            assert np.abs(r[key][:, 0, v] - ref[:, j]).max() <= 2e-3, key
        free = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (2, 0), (2, 2)]
        for (line, column), want in zip(free, np.sqrt(np.diag(cov)), strict=True):
            assert abs(r["crlb"][line, column, 0, v] / want - 1) <= 0.01, (v, line, column)


def test_amares_rejects_noise_and_bad_ties(solve):
    rng = np.random.default_rng(2)
    noise = (rng.standard_normal((512, 1, 100)) + 1j * rng.standard_normal((512, 1, 100))).astype(
        np.complex64
    )
    assert solve("amares", noise, {"initial": INITIAL}, dt=DT)["valid"].mean() <= 0.01
    ties = np.tile(np.array([-1.0, 1.0, 0.0], np.float32), (3, 4, 1))
    ties[1, 0] = [1, 1, 0]
    with pytest.raises(ValueError, match="not a free resonance"):
        solve("amares", noise, {"initial": INITIAL, "ties": ties}, dt=DT)


@pytest.mark.skipif("cuda" not in DEVICES, reason="no CUDA device")
def test_cuda_is_the_cpu():
    y, _, cp = dce(400, 0.02, seed=4)
    iv, _ = ivim_series(400, 3.0, seed=4)
    bo, _ = boluses(400, 0.02, seed=4)
    pa, ca, _ = passage(4.0, n=400)
    cases = [
        ("ivim_segmented", iv, {"b_values": B}),
        ("ivim_lm", iv, {"b_values": B}),
        ("tofts_linear", y, {"time": T, "aif": cp}),
        ("tofts_lm", y, {"time": T, "aif": cp}),
        ("gamma_variate_fit", bo, {"time": T}),
        ("dsc_svd", pa, {"time": T, "aif": ca}),
    ]
    # One, three and five lines: a device kernel each.
    lines = np.vstack([TRUE, [[3.0, -300.0, 10.0, 0.3], [3.0, 320.0, 10.0, 0.3]]])
    for k in (1, 3, 5):
        start = (lines[:k, 1:3] + [3.0, 2.0]).astype(np.float32)
        data = fids(64, 0.2, seed=4, lines=lines[:k])
        cases.append(("amares", data, {"initial": INITIAL if k == 3 else start}))
    from spectramr_io import solvers

    failed = []
    for name, data, arrays in cases:
        kw = {"dt": DT} if name == "amares" else {}
        x = torch.as_tensor(data).to(torch.complex64)
        moved = torch.view_as_real(x)
        nudged = torch.view_as_complex(torch.nextafter(moved, 2 * moved))
        cpu, near, cuda = (
            solvers.solve(
                name,
                v.to(d),
                arrays={k: torch.as_tensor(a).to(d) for k, a in arrays.items()},
                **kw,
            )
            for v, d in ((x, "cpu"), (nudged, "cpu"), (x, "cuda"))
        )
        host, device = cpu.outputs, cuda.outputs
        assert cuda.status() == cpu.status(), name
        assert torch.equal(cuda.info["valid_share"].cpu(), cpu.info["valid_share"]), name
        for key in host:
            assert device[key].is_cuda, (name, key)
            a, b = host[key].numpy(), device[key].cpu().numpy()
            if key == "iterations":
                # A count that rounding moves: the device may differ about as often as one ulp does.
                flips, own = (a != b).sum(), (a != near.outputs[key].numpy()).sum()
                if flips > 3 * own:
                    failed.append((name, key, int(flips), int(own)))
            elif not np.allclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True):
                failed.append((name, key))
    assert not failed


def test_amares_refuses_what_it_would_have_changed_silently(solve):
    y = fids(1, 0.0)
    for at, value in (((0, 0), np.nan), ((0, 1), np.inf), ((1, 1), 150.0), ((1, 1), -1.0)):
        initial = INITIAL.copy()
        initial[at] = value
        match = "linewidth_max" if np.isfinite(value) else "NaN or an infinity"
        with pytest.raises(ValueError, match=match):
            solve("amares", y, {"initial": initial}, dt=DT)
    ties = np.tile(np.array([-1.0, 1.0, 0.0], np.float32), (3, 4, 1))
    for source in (-2.0, -0.5):
        ties[0, 3, 0] = source
        with pytest.raises(ValueError, match="not a free resonance"):
            solve("amares", y, {"initial": INITIAL, "ties": ties}, dt=DT)
