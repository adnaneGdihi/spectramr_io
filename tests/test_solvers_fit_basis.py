"""``quest`` and ``spectrum_basis_fit`` on simulated proton spectra (``_spectro_problems``) against
the float64 references of ``_spectro_reference``, on the host and, where there is one, the device."""

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy.optimize")
from _spectro_problems import DT, F0, SPINS, macromolecules, metabolites, mixture, noise
from _spectro_reference import SpectrumFit, TimeFit
from scipy.optimize._numdiff import approx_derivative
from test_solvers_fit_lm import DEVICES, solve  # noqa: F401  (the fixture)

NAMES = list(SPINS)
K, N = len(NAMES), 1024
AMOUNTS = np.array([10.0, 8.0, 2.0, 9.0, 6.0, 2.0])
METHODS = {"quest": {}, "spectrum_basis_fit": {"f0_mhz": F0}}
WINDOW, KNOTS = (0.2, 4.0), 0.15


@pytest.fixture(scope="module")
def basis():
    return metabolites(NAMES, N)


def planted(voxels, seed=0):
    """Amounts, shifts, broadenings ``(K, V)`` and phases ``(V,)``."""
    rng = np.random.default_rng(seed)
    return (
        AMOUNTS[:, None] * rng.uniform(0.8, 1.2, (K, voxels)),
        rng.uniform(-6, 6, voxels) + rng.normal(0, 0.3, (K, voxels)),
        4 + rng.normal(0, 0.4, (K, voxels)),
        rng.uniform(-3, 3, voxels),
    )


def fit(solve, name, y, basis, **kw):  # noqa: F811
    arrays = {"basis": np.asarray(basis, np.complex64)}
    kw = {"dt": DT, **METHODS[name], **kw}
    return solve(name, np.asarray(y, np.complex64)[:, None], arrays, **kw)


def estimates(r):
    return [r[key][:, 0] for key in ("amplitudes", "shifts_hz", "broadenings_hz")]


def test_the_simulated_multiplets_are_those_of_first_order_theory():
    """Lactate at a high field: a doublet 1:1 of three protons at 1.31 ppm, a quartet 1:3:3:1 of one
    at 4.10."""
    f0, dt = 1000.0, 1e-4
    y = metabolites(["Lac"], 1 << 16, dt, width=0.5, f0=f0)[0]
    spectrum = np.fft.fft(y).real * dt
    f = np.fft.fftfreq(len(y), dt) / f0 + 4.65

    def lines(centre, offsets):
        at = [np.abs(f - (centre + o * 6.933 / f0)).argmin() for o in offsets]
        return np.array([spectrum[i - 3 : i + 4].max() for i in at])

    np.testing.assert_allclose(np.divide(*lines(1.3142, (-0.5, 0.5))), 1, atol=0.1)
    quartet = lines(4.0974, (-1.5, -0.5, 0.5, 1.5))
    np.testing.assert_allclose(quartet / quartet.sum(), [1 / 8, 3 / 8, 3 / 8, 1 / 8], atol=0.02)
    assert y[0].real == pytest.approx(4, rel=1e-9)


@pytest.mark.parametrize("name", METHODS)
def test_recovers_planted_metabolites(solve, basis, name):  # noqa: F811
    a, s, d, phase = planted(12)
    r = fit(solve, name, mixture(basis, a, s, d, phase), basis)
    assert (r["valid"] == 1).all()
    amounts, shifts, widths = estimates(r)
    np.testing.assert_allclose(amounts, a, rtol=2e-4)
    np.testing.assert_allclose(shifts, s, atol=1e-3)
    np.testing.assert_allclose(widths, d, atol=3e-3)
    np.testing.assert_allclose(np.exp(1j * r["phase_rad"][0]), np.exp(1j * phase), atol=1e-4)


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("k", [1, 5])
def test_takes_any_number_of_signals(solve, basis, name, k):  # noqa: F811
    a, s, d, phase = (p[..., :k, :] if p.ndim == 2 else p for p in planted(5, 17))
    r = fit(solve, name, mixture(basis[:k], a, s, d, phase), basis[:k])
    assert (r["valid"] == 1).all()
    np.testing.assert_allclose(estimates(r)[0], a, rtol=2e-4)


@pytest.mark.parametrize("skip", [0, 20])
def test_quest_is_scipy_least_squares(solve, basis, skip):  # noqa: F811
    a, s, d, phase = planted(4, 1)
    y = mixture(basis, a, s, d, phase) + noise((N, 4), 1.0, 2)
    r = fit(solve, "quest", y, basis, n_truncate=skip)
    assert (r["valid"] == 1).all()
    for v in range(4):
        reference = TimeFit(y[:, v], basis, skip)
        start = np.concatenate([a[:, v], s[:, v], d[:, v], phase[v : v + 1]])
        numeric = approx_derivative(reference.residual, start, method="3-point")
        np.testing.assert_allclose(reference.jacobian(start), numeric, atol=1e-5)
        x, sd = reference.solve(start)
        got = np.concatenate([e[:, v] for e in estimates(r)] + [r["phase_rad"][:, v]])
        got[-1] += 2 * np.pi * np.round((x[-1] - got[-1]) / (2 * np.pi))
        assert (np.abs(got - x) <= 2e-3 * np.nan_to_num(sd) + 1e-6 * np.abs(x)).all()
        crlb = r["crlb"][:, :, 0, v].T.ravel()
        np.testing.assert_allclose(crlb, sd[:-1], rtol=2e-3)
        norm = np.linalg.norm(reference.residual(x))
        np.testing.assert_allclose(r["residual"][0, v], norm, rtol=1e-5)


@pytest.mark.parametrize("slope_sd", [0.0, 0.2])
def test_the_spectrum_fit_is_scipy_least_squares(solve, basis, slope_sd):  # noqa: F811
    a, s, d, phase = planted(3, 3)
    y = mixture(basis, a, s, d, phase) + noise((N, 3), 1.0, 4)
    y = y + macromolecules(N)[:, None] * np.exp(1j * phase)
    r = fit(solve, "spectrum_basis_fit", y, basis, phase_slope_sd=slope_sd)
    assert (r["valid"] == 1).all()
    for v in range(3):
        sd_all = (0.5, 1.0, slope_sd)
        reference = SpectrumFit(y[:, v], basis, WINDOW, KNOTS, smoothness=0.1, sd=sd_all)
        start = np.concatenate(
            [a[:, v], s[:, v], d[:, v], [phase[v], 0], np.zeros(reference.count)]
        )
        reference.noise = 0.3
        numeric = approx_derivative(reference.residual, start + 0.01, method="3-point")
        np.testing.assert_allclose(reference.jacobian(start + 0.01), numeric, atol=1e-5)
        x, sd, baseline = reference.solve(start)
        got = np.concatenate([e[:, v] for e in estimates(r)] + [r["phase_rad"][:, v]])
        got = np.append(got, r["phase_slope"][0, v])
        got[-2] += 2 * np.pi * np.round((x[3 * K] - got[-2]) / (2 * np.pi))
        assert (np.abs(got - x[: 3 * K + 2]) <= 5e-3 * sd[: 3 * K + 2] + 1e-6).all()
        crlb = r["crlb"][:, :, 0, v].T.ravel()
        np.testing.assert_allclose(crlb, sd[: 3 * K], rtol=5e-3)
        # The baseline returns on the N bins of the orthonormal spectrum: every second of the 2 N.
        full = np.zeros(2 * N)
        full[reference.keep] = baseline
        np.testing.assert_allclose(
            r["baseline"][:, 0, v].real, full[::2], atol=2e-3 * np.abs(baseline).max()
        )


def test_the_deviations_are_the_spread_over_noise(solve, basis):  # noqa: F811
    """For ``quest`` the stated deviation is the spread; the penalty of the other fit makes its own
    the larger one, and the spread is what linear theory gives."""
    voxels = 600
    a, s, d, phase = (np.repeat(p[..., :1], voxels, -1) for p in planted(1, 5))
    clean = mixture(basis, a, s, d, phase)
    y = clean + noise((N, voxels), 1.0, 6)
    truth = np.concatenate([a[:, 0], s[:, 0], d[:, 0], [phase[0], 0]])
    # The strong signals; the spread of 600 draws is known to 3 %.
    strong = np.concatenate([np.arange(K - 1) + j * K for j in range(3)])
    for name, off in (("quest", {}), ("spectrum_basis_fit", {"shift_sd": 0, "broadening_sd": 0})):
        r = fit(solve, name, y, basis, **off)
        ok = r["valid"][0] == 1
        assert ok.mean() > 0.99
        got = np.concatenate(estimates(r))[:, ok]
        stated = np.median(r["crlb"][:, :, 0][..., ok], axis=-1).T.ravel()
        expected = stated
        if name != "quest":
            theory = SpectrumFit(clean[:, 0], basis, WINDOW, KNOTS, smoothness=0.1)
            expected = theory.spread(np.append(truth, np.zeros(theory.count)), 1.0)
            assert (expected[strong] < 1.02 * stated[strong]).all()
        ratio = got.std(1)[strong] / expected[strong]
        assert ((ratio > 0.88) & (ratio < 1.12)).all(), (name, ratio)
        off_by = np.abs(got.mean(1) - truth[: 3 * K])[strong]
        assert (off_by < 0.25 * stated[strong]).all(), name


def test_the_background_is_told_from_the_metabolites(solve, basis):  # noqa: F811
    """Broad lines add a bias to a plain fit; both baselines take most of it away."""
    a, s, d, phase = planted(20, 7)
    background = macromolecules(N)[:, None] * np.exp(1j * phase)
    y = mixture(basis, a, s, d, phase) + background + noise((N, 20), 0.5, 8)
    main = [0, 1, 2, 3, 4]

    def error(r):
        assert (r["valid"] == 1).all()
        return np.abs(estimates(r)[0] / a - 1)[main].mean()

    prior = {"shift_sd": 0.5, "broadening_sd": 1.0}
    plain = error(fit(solve, "quest", y, basis, **prior))
    subtracted = fit(solve, "quest", y, basis, n_truncate=40, subtract_background=True, **prior)
    spectrum = fit(solve, "spectrum_basis_fit", y, basis)
    assert plain > 0.05
    assert error(subtracted) < 0.5 * plain
    assert error(spectrum) < 0.5 * plain
    left = np.linalg.norm(subtracted["baseline"][:, 0] - background) / np.linalg.norm(background)
    assert left < 0.35


def test_the_subtracted_background_is_the_hsvd_of_the_early_residual(solve, basis):  # noqa: F811
    a, s, d, phase = planted(2, 9)
    y = mixture(basis, a, s, d, phase) + noise((N, 2), 0.2, 10)
    y = y + macromolecules(N)[:, None] * np.exp(1j * phase)
    kw = {"n_truncate": 30, "background_rank": 6, "background_points": 64}
    r = fit(solve, "quest", y, basis, subtract_background=True, **kw)
    assert (r["valid"] == 1).all()
    for v in range(2):
        start = np.concatenate([a[:, v], s[:, v], d[:, v], phase[v : v + 1]])
        first = TimeFit(y[:, v], basis, 30)
        x, _ = first.solve(start)
        left = y[:, v] - np.exp(1j * x[-1]) * (first._signals(np.append(x[:-1], 0)).T @ x[:K])
        hankel = np.lib.stride_tricks.sliding_window_view(left[:64], 32)
        w = np.linalg.svd(hankel)[2][:6].T
        poles = np.linalg.eigvals(np.linalg.lstsq(w[:-1], w[1:], rcond=None)[0])
        c = np.linalg.lstsq(poles ** np.arange(64)[:, None], left[:64], rcond=None)[0]
        kept = np.abs(poles) < 1
        model = poles[kept] ** np.arange(N)[:, None] @ c[kept]
        off = np.linalg.norm(r["baseline"][:, 0, v] - model) / np.linalg.norm(model)
        assert off < 5e-3
        x, _ = TimeFit(y[:, v] - model, basis).solve(start)
        np.testing.assert_allclose(r["amplitudes"][:, 0, v], x[:K], rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("name", METHODS)
def test_a_wrong_sign_axis_or_unit_does_not_pass(solve, basis, name):  # noqa: F811
    a, s, d, phase = planted(3, 11)
    y = mixture(basis, a, s, d, phase)

    def wrong(**kw):
        r = fit(solve, name, **{"y": y, "basis": basis, **kw})
        got = estimates(r)[0]
        return (r["valid"] == 0) | (np.abs(got / a - 1).max(0) > 0.05)

    assert not wrong().any()
    if name == "quest":
        assert wrong(basis=basis.conj()).all()
        # Twice the dwell time halves every shift and broadening; milliseconds are refused.
        got = estimates(fit(solve, name, y, basis, dt=2 * DT))[1]
        np.testing.assert_allclose(got, s / 2, atol=1e-2)
        with pytest.raises(ValueError, match="bandwidth"):
            wrong(dt=DT * 1e3)
    else:
        with pytest.raises(ValueError, match="ppm window"):
            wrong(basis=basis.conj())
        with pytest.raises(ValueError, match="bandwidth"):
            wrong(f0_mhz=F0 * 1e6)
        # The window of another nucleus' axis: water at 0 ppm.
        with pytest.raises(ValueError, match="window"):
            wrong(ppm_centre=0.0)


@pytest.mark.parametrize("name", METHODS)
def test_refusals_and_voxels_without_a_fit(solve, basis, name):  # noqa: F811
    a, s, d, phase = planted(4, 12)
    y = mixture(basis, a, s, d, phase)
    y[:, 0] = 0
    y[:, 1] = noise((N,), 1.0, 13)
    r = fit(solve, name, y, basis)
    assert r["valid"][0].tolist() == [0, 0, 1, 1]
    assert r["reason"][0, 0] == 1
    assert r["reason"][0, 1] in (2, 3, 5)
    assert np.isnan(r["amplitudes"][:, 0, :2]).all()
    twice = np.concatenate([basis, basis[:1]])
    for text, kw in {
        "combination of those before it": {"basis": twice},
        "less than": {"basis": np.concatenate([basis[:1], 0 * basis[:1]])},
        "basis": {"basis": basis[:, : N // 2]},
        "dt": {"dt": 0.0},
    }.items():
        with pytest.raises(ValueError, match=text):
            fit(solve, name, **{"y": y, "basis": basis, **kw})
    with pytest.raises(ValueError, match="too few|two independent"):
        fit(
            solve, name, y[:18], basis[:, :18], **({} if name == "quest" else {"knot_spacing": 2.0})
        )
    if name == "quest":
        with pytest.raises(ValueError, match="n_truncate"):
            fit(solve, name, y, basis, subtract_background=True)
    else:
        with pytest.raises(ValueError, match="bandwidth"):
            fit(solve, name, y, basis, ppm_max=20.0)
        with pytest.raises(ValueError, match="splines"):
            fit(solve, name, y, basis, knot_spacing=0.01)


@pytest.mark.parametrize("name", METHODS)
def test_a_basis_on_a_finer_raster_is_read_at_the_data_s(solve, name):  # noqa: F811
    fine = metabolites(NAMES, 2 * N, DT / 2)
    a, s, d, phase = planted(3, 14)
    y = mixture(fine[:, ::2], a, s, d, phase)
    r = fit(solve, name, y, fine, basis_dt=DT / 2)
    np.testing.assert_allclose(estimates(r)[0], a, rtol=3e-4)
    with pytest.raises(ValueError, match="basis_dt"):
        fit(solve, name, y, fine, basis_dt=DT / 1.7)


@pytest.mark.skipif(len(DEVICES) == 1, reason="needs CUDA")
@pytest.mark.parametrize("name", ["quest", "subtract", "spectrum_basis_fit"])
def test_the_device_fits_what_the_host_fits(basis, name):
    from spectramr_io import solvers

    a, s, d, phase = planted(48, 15)
    y = mixture(basis, a, s, d, phase) + macromolecules(N)[:, None] * np.exp(1j * phase)
    y = (y + noise((N, 48), 1.0, 16)).astype(np.complex64).reshape(N, 6, 8)
    y[:, 0, 0] = 0
    kw: dict[str, Any] = dict(METHODS.get(name, {}), dt=DT)
    if name == "subtract":
        kw.update(n_truncate=30, subtract_background=True)
    elif name == "quest":
        kw.update(shift_sd=0.5, broadening_sd=1.0)
    else:
        kw.update(phase_slope_sd=0.2)
    outputs = []
    for device in ("cpu", "cuda"):
        b = torch.as_tensor(basis.astype(np.complex64)).to(device)
        method = "quest" if name == "subtract" else name
        r = solvers.solve(method, torch.as_tensor(y).to(device), arrays={"basis": b}, **kw)
        assert all(v.device.type == device for v in r.outputs.values())
        outputs.append({k: v.cpu().numpy() for k, v in r.outputs.items()})
    host, device = outputs
    assert host["valid"].sum() >= 40
    np.testing.assert_array_equal(host["valid"], device["valid"])
    np.testing.assert_array_equal(host["reason"], device["reason"])
    ok = host["valid"][0] == 1
    # The subtracted background is stored in float32 between the fits.
    bound = 1e-3 if name == "subtract" else 1e-5
    for key in host.keys() - {"iterations", "valid", "reason"}:
        h, g = host[key][..., ok], device[key][..., ok]
        if key == "phase_rad":
            h, g = np.exp(1j * h), np.exp(1j * g)
        np.testing.assert_array_equal(np.isnan(h), np.isnan(g))
        worst = np.nanmax(np.abs(h - g)) / np.nanmax(np.abs(h))
        print(f"parity {name} {key} {worst:.2e}")
        assert worst <= bound, key
