"""``r2star_b0_lm``, and what every iterative row shares, against SciPy and NumPy in float64, on the host
and, where there is one, the device."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _data_roots import DB
from spectramr_io import gpu, solvers

optimize = pytest.importorskip("scipy.optimize")

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() and gpu.available() else [])
TE = np.array([2.0, 4.3, 6.6, 8.9, 11.2, 13.5], np.float32)
FA = np.array([2.0, 5.0, 10.0, 15.0, 22.0], np.float32)
TR = 15.0
#: Unequal spacings, the closest first.
TE_ODD = np.array([2.0, 4.0, 7.0, 12.0, 20.0], np.float32)


@pytest.fixture(params=DEVICES)
def solve(request):
    def run(name, y, arrays, **kw):
        """Solve ``y (E, H, W)``; the outputs as NumPy arrays."""
        a = {k: torch.as_tensor(np.asarray(v)).to(request.param) for k, v in arrays.items()}
        y = torch.as_tensor(np.asarray(y), dtype=torch.complex64).to(request.param)
        r = solvers.solve(name, y, arrays=a, **kw)
        return {k: v.cpu().numpy() for k, v in r.outputs.items()}

    return run


def complex_noise(rng, shape, sigma):
    return sigma * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def spgr(fa, t1, m0, b1=1.0):
    a = np.radians(fa.astype(np.float64))[:, None] * b1
    e1 = np.exp(-TR / t1)
    return m0 * np.sin(a) * (1 - e1) / (1 - e1 * np.cos(a))


def vfa(n, sigma, seed=0, t1=(200.0, 3000.0)):
    rng = np.random.default_rng(seed)
    truth = {"t1": rng.uniform(*t1, n), "m0": rng.uniform(500, 1500, n)}
    b1 = rng.uniform(0.7, 1.3, n).astype(np.float32)
    y = spgr(FA, truth["t1"], truth["m0"], b1.astype(np.float64))
    y = np.abs(y + complex_noise(rng, y.shape, sigma))
    return y.astype(np.float32)[:, None], truth, b1[None]


# ---- R2* and B0 ----


def echoes(te, n, sigma, seed=0, r2=(0.005, 0.2), f=(-150.0, 150.0)):
    rng = np.random.default_rng(seed)
    truth = {
        "r2star": rng.uniform(*r2, n),
        "b0": rng.uniform(*f, n),
        "s0": rng.uniform(50, 150, n),
        "phase0": rng.uniform(-3, 3, n),
    }
    t = te.astype(np.float64)[:, None]
    y = (
        truth["s0"]
        * np.exp(1j * truth["phase0"])
        * np.exp(t * (-truth["r2star"] + 2j * np.pi * 1e-3 * truth["b0"]))
    )
    y = y + complex_noise(rng, y.shape, sigma)
    return y.astype(np.complex64)[:, None], truth


def r2_residual(p, t, z):
    s = (p[0] + 1j * p[1]) * np.exp(t * (-p[2] + 2j * np.pi * 1e-3 * p[3]))
    return np.concatenate([(s - z).real, (s - z).imag])


@pytest.mark.parametrize("te", [TE, TE_ODD])
def test_planted_echoes_are_recovered(solve, te):
    y, truth = echoes(te, 500, 0.0)
    r = solve("r2star_b0_lm", y, {"te": te})
    assert (r["valid"] == 1).all()
    for name, want in truth.items():
        assert np.abs(r[name][0] - want).max() <= 1e-3 * max(1.0, np.abs(want).max()) / 10, name
    assert np.isclose(r["alias_limit"], 500 / np.diff(te).min())


def test_r2star_b0_is_scipy_least_squares(solve):
    y, truth = echoes(TE, 200, 1.0, seed=1)
    r = solve("r2star_b0_lm", y, {"te": TE}, variance=True)
    assert (r["valid"] == 1).all()
    t = TE.astype(np.float64)
    for v in range(200):
        c = truth["s0"][v] * np.exp(1j * truth["phase0"][v])
        start = [c.real, c.imag, truth["r2star"][v], truth["b0"][v]]
        z = y[:, 0, v].astype(np.complex128)
        fit = optimize.least_squares(
            r2_residual, start, args=(t, z), x_scale="jac", xtol=1e-12, ftol=1e-12
        )
        cov = np.linalg.inv(fit.jac.T @ fit.jac) * (2 * fit.cost / (2 * len(t) - 4))
        assert abs(r["r2star"][0, v] - fit.x[2]) <= 1e-5, v
        assert abs(r["b0"][0, v] - fit.x[3]) <= 1e-2, v
        assert abs(r["s0"][0, v] / np.hypot(*fit.x[:2]) - 1) <= 1e-4, v
        assert abs(r["residual"][0, v] / np.sqrt(2 * fit.cost) - 1) <= 1e-4, v
        assert abs(r["r2star_var"][0, v] / cov[2, 2] - 1) <= 1e-2, v
        assert abs(r["b0_var"][0, v] / cov[3, 3] - 1) <= 1e-2, v


def test_every_valid_voxel_is_stationary(solve):
    """``valid`` is a claim of convergence: checked in float64 outside the solver."""
    y, _ = echoes(TE_ODD, 2000, 8.0, seed=7, r2=(0.005, 0.3))
    r = solve("r2star_b0_lm", y, {"te": TE_ODD})
    t = TE_ODD.astype(np.float64)
    ok = np.flatnonzero(r["valid"][0])
    assert len(ok) > 800
    for v in ok:
        c = r["s0"][0, v] * np.exp(1j * r["phase0"][0, v])
        p = np.array([c.real, c.imag, r["r2star"][0, v], r["b0"][0, v]], np.float64)
        s = np.exp(t * (-p[2] + 2j * np.pi * 1e-3 * p[3]))
        model = (p[0] + 1j * p[1]) * s
        res = model - y[:, 0, v]
        jac = np.stack([s, 1j * s, -t * model, 2j * np.pi * 1e-3 * t * model], 1)
        cos = np.abs((jac.conj().T @ res).real) / np.linalg.norm(jac, axis=0) / np.linalg.norm(res)
        assert cos.max() <= 1e-2, (v, cos)


def test_the_variances_are_the_spread_over_noise(solve):
    rng = np.random.default_rng(3)
    t = TE.astype(np.float64)[:, None]
    clean = 100 * np.exp(1j) * np.exp(t * (-0.05 + 2j * np.pi * 1e-3 * 40))
    y = (clean + complex_noise(rng, (len(TE), 20000), 1.0)).astype(np.complex64)
    r = solve("r2star_b0_lm", y.reshape(len(TE), 100, 200), {"te": TE}, variance=True)
    for name in ("r2star", "b0", "s0", "phase0"):
        assert abs(r[name + "_var"].mean() / r[name].var() - 1) <= 0.05, name


@pytest.mark.parametrize(
    "te", [TE[:3], TE_ODD, TE, np.arange(2, 22, 2.5, np.float32), np.arange(2, 26, 1.5, np.float32)]
)
def test_pure_noise_is_valid_no_more_often_than_significance(solve, te):
    n, level = 200000, 0.005
    noise = complex_noise(np.random.default_rng(5), (len(te), 400, 500), 1.0)
    r = solve("r2star_b0_lm", noise, {"te": te}, significance=level)
    rate = r["valid"].mean()
    assert rate <= level + 3 * np.sqrt(level / n), rate
    assert np.isnan(r["r2star"][r["valid"] == 0]).all()


@pytest.mark.parametrize("sigma", [1.0, 5.0])
def test_validity_keeps_a_genuine_signal(solve, sigma):
    for r2 in (0.001, 0.02, 0.1):
        y, _ = echoes(TE, 4000, sigma, seed=4, r2=(r2, r2))
        r = solve("r2star_b0_lm", y.reshape(len(TE), 40, 100), {"te": TE})
        ok = r["valid"].ravel() == 1
        assert ok.mean() >= 0.98, (r2, sigma, ok.mean())
        err = r["r2star"].ravel()[ok] - r2
        assert abs(np.median(err)) <= 0.1 * err.std(), (r2, np.median(err), err.std())


@pytest.mark.parametrize("sigma", [0.0, 2.0])
@pytest.mark.parametrize("te", [TE_ODD, np.array([2.0, 4, 6, 8, 13], np.float32)])
def test_unequal_echoes_are_not_wrong_beyond_the_closest_pair(solve, te, sigma):
    limit = 500 / np.diff(te).min()
    rng = np.random.default_rng(8)
    n = 4000
    f = rng.uniform(1.05 * limit, 1.9 * limit, n) * rng.choice([-1, 1], n)
    y, truth = echoes(te, n, sigma, seed=9, r2=(0.01, 0.1))
    t = te.astype(np.float64)[:, None]
    y = y * np.exp(2j * np.pi * 1e-3 * t * (f - truth["b0"]))[:, None]
    r = solve("r2star_b0_lm", y, {"te": te})
    ok = r["valid"][0] == 1
    # Both sets repeat at 1000 Hz.
    err = (r["b0"][0] - f + 500) % 1000 - 500
    wrong = ok & (np.abs(err) > 20)
    assert ok.mean() >= 0.9 and wrong.mean() <= 0.005, (ok.mean(), wrong.mean())


@pytest.mark.parametrize("name", ["r2star_b0_lm", "t1_vfa", "t1_vfa_lm"])
@pytest.mark.parametrize("value", [0.0, 1e-9])
def test_a_zero_or_floored_sample_is_invalid(solve, name, value):
    if name == "r2star_b0_lm":
        y, _ = echoes(TE, 3, 0.0)
        arrays, kw = {"te": TE}, {}
    else:
        y, _, _ = vfa(3, 0.0)
        arrays, kw = {"flip_angle": FA}, {"tr": TR}
    y = y.copy()
    y[2, 0, 1] *= value
    r = solve(name, y, arrays, **kw)
    assert r["valid"][0].tolist() == [1, 0, 1] or name != "r2star_b0_lm"
    assert r["valid"][0, 1] == 0 and r["reason"][0, 1] == 1


@pytest.mark.parametrize("name", ["r2star_b0_lm", "t1_vfa_lm"])
def test_the_iteration_limit_is_visible(name):
    if name == "r2star_b0_lm":
        y, _ = echoes(TE, 50, 3.0)
        arrays, kw = {"te": TE}, {}
    else:
        y, _, _ = vfa(50, 3.0)
        arrays, kw = {"flip_angle": FA}, {"tr": TR}
    a = {k: torch.as_tensor(v) for k, v in arrays.items()}
    y = torch.as_tensor(y, dtype=torch.complex64)
    full = solvers.solve(name, y, arrays=a, **kw)
    assert full.status() == ["converged"] and full.info["iterations"].item() > 1
    assert full.info["iterations"].item() == full.outputs["iterations"].nan_to_num().max()
    short = solvers.solve(name, y, arrays=a, max_iter=1, gtol=1e-300, xtol=1e-300, **kw)
    assert short.status() == ["max_iter"] and (short.outputs["reason"] == 5).any()
    assert not any(k.endswith("_var") for k in full.outputs)


def test_a_dead_or_out_of_bound_voxel_is_nan(solve):
    t = TE.astype(np.float64)
    y = np.stack([np.zeros(6), 100 * np.exp(-t * 3.0), 100 * np.exp(-t * 0.05)], 1)[:, None]
    r = solve("r2star_b0_lm", y, {"te": TE})
    assert r["valid"].tolist() == [[0, 0, 1]]
    assert r["reason"][0].tolist()[0] == 1 and r["reason"][0, 1] in (1, 2)
    assert np.isnan(r["r2star"][0, :2]).all()


@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_no_map_depends_on_the_scale(solve, scale):
    y, _ = echoes(TE, 300, 1.0, seed=6)
    a, b = (solve("r2star_b0_lm", y * s, {"te": TE}, variance=True) for s in (1.0, scale))
    assert (a["valid"] == b["valid"]).all()
    for name in ("r2star", "b0", "phase0", "r2star_var", "b0_var"):
        assert np.allclose(a[name], b[name], rtol=1e-4, atol=1e-7), name
    assert np.allclose(a["s0"] * scale, b["s0"], rtol=1e-5)


@pytest.mark.parametrize(
    "name, arrays, kw, match",
    [
        ("r2star_b0_lm", {"te": TE[::-1].copy()}, {}, "increase"),
        ("r2star_b0_lm", {"te": TE[:2]}, {}, "E >= 3"),
        ("r2star_b0_lm", {"te": TE}, {"r2star_min": 3.0}, "r2star_min < r2star_max"),
        ("t1_vfa", {"flip_angle": FA * 0 + 200}, {"tr": TR}, "distinct"),
        ("t1_vfa", {"flip_angle": FA + 170}, {"tr": TR}, r"\(0, 180\)"),
        ("t1_vfa_lm", {"flip_angle": FA}, {"tr": TR, "max_iter": 5000}, "max_iter"),
        ("t1_vfa", {"flip_angle": FA, "b1": np.ones((2, 2), np.float32)}, {"tr": TR}, "b1"),
    ],
)
def test_bad_options_are_refused(solve, name, arrays, kw, match):
    e = len(next(iter(arrays.values())))
    with pytest.raises(ValueError, match=match):
        solve(name, np.ones((e, 1, 3)), arrays, **kw)


def test_r2star_of_a_real_multi_echo_scan_is_the_magnitude_fit(solve):
    """The gold-standard spin echo: the echoes keep one phase, so ``b0`` is small and R2 agrees
    with the magnitude's."""
    path = Path(DB) / "external/qmri_bloch_inversion/raw/data_GSM_t2.cfl"
    if not path.is_file():
        pytest.skip("needs qmri_bloch_inversion under $SPECTRAMR_DATABASES")
    k = torch.from_numpy(np.array(np.memmap(path, np.complex64, "r", shape=(12, 20, 256, 512))))
    img = torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
    )[:, :, ::2, 128:384:2].numpy()
    # Coils combined with the phase of the first echo.
    y = (img * img[:1].conj()).sum(1) / np.sqrt((np.abs(img[0]) ** 2).sum(0))
    te = (15.0 + 40.0 * np.arange(12)).astype(np.float32)
    r = solve("r2star_b0_lm", y, {"te": te}, r2star_max=1.0)
    magnitude = solve("r2star_varpro", np.abs(y), {"te": te})
    inside = np.abs(y[0]) > 0.3 * np.abs(y[0]).max()
    both = inside & (r["valid"] == 1) & (magnitude["valid"] == 1)
    assert both.sum() > 0.5 * inside.sum(), (both.sum(), inside.sum())
    ratio = np.median(r["r2star"][both] / magnitude["r2star"][both])
    assert abs(ratio - 1) < 0.05, ratio
    assert np.median(np.abs(r["b0"][both])) < 2.0, np.median(np.abs(r["b0"][both]))
