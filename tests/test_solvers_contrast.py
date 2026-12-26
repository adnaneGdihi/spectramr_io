"""ASL, magnetisation transfer, CEST and thermometry rows against their published formulas, SciPy
and planted parameters, on the host and, where there is one, the device."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from spectramr_io import solvers, thermometry
from test_solvers_fit_lm import DEVICES
from test_solvers_fit_lm import solve as shared_solve

solve = shared_solve
optimize = pytest.importorskip("scipy.optimize")

T1B, T1T, TAU, ALPHA, LAM = 1.65, 1.3, 1.8, 0.85, 0.9
PLDS = np.array([0.2, 0.6, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0], np.float32)
OFFSETS = np.concatenate([[-300.0], np.arange(-6.0, 6.01, 0.25)]).astype(np.float32)


def pcasl(cbf, m0, pld, tau=TAU, alpha=ALPHA):
    """dM of the consensus formula, inverted for the signal."""
    f = cbf / 6000.0
    decay = np.exp(-pld / T1B) * (1 - np.exp(-tau / T1B))
    return 2 * alpha * m0 * f * T1B * decay / LAM


def buxton(cbf, att, m0, pld, t1t=T1T, tau=TAU, alpha=ALPHA):
    """The pCASL general kinetic model in float64, integrated as a convolution."""
    f = cbf / 6000.0 / LAM
    out = []
    for d in np.atleast_1d(pld):
        t = d + tau
        s = np.linspace(0.0, t, 20001)
        arrived = ((t - s >= att) & (t - s < att + tau)).astype(float)
        # c(t) = 2 alpha e^{-att/T1b} over the bolus, r(s) = e^{-s/T1t} with no outflow
        arrived = arrived * np.exp(-s / t1t)
        out.append(2 * alpha * m0 * f * np.exp(-att / T1B) * np.trapezoid(arrived, s))
    return np.array(out)


def test_asl_cbf_is_the_consensus_formula(solve):
    rng = np.random.default_rng(0)
    cbf, m0 = rng.uniform(10, 90, (6, 7)), rng.uniform(500, 1500, (6, 7))
    for labelling, delay, tau in (("pcasl", 1.8, 1.8), ("pasl", 1.8, 0.8)):
        if labelling == "pcasl":
            dm = pcasl(cbf, m0, delay)
        else:
            dm = 2 * 0.98 * m0 * (cbf / 6000.0) * tau * np.exp(-delay / T1B) / LAM
        control = 0.3 * m0
        y = np.stack([control, control - dm, control, control - dm])
        out = solve(
            "asl_cbf",
            y,
            {"label": np.array([1, -1, 1, -1], np.float32), "m0": m0.astype(np.float32)},
            labelling=labelling,
            tau=tau,
            delay=delay,
            t1_blood=T1B,
        )
        assert (out["valid"] == 1).all()
        np.testing.assert_allclose(out["cbf"], cbf, rtol=1e-4)


def test_asl_cbf_m0_recovery_and_noise(solve):
    rng = np.random.default_rng(1)
    cbf = np.full((40, 50), 60.0)
    m0 = np.full((40, 50), 1000.0)
    dm = pcasl(cbf, m0, 1.8)[None] + rng.normal(0, 1.0, (30, 40, 50))
    out = solve(
        "asl_cbf",
        dm,
        {
            "label": np.ones(30, np.float32),
            "m0": (m0 * (1 - np.exp(-2.0 / 1.3))).astype(np.float32),
        },
        labelling="pcasl",
        tau=TAU,
        delay=1.8,
        t1_blood=T1B,
        m0_tr=2.0,
    )
    sigma = 1.0 / np.sqrt(30) / pcasl(60.0, 1000.0, 1.8) * 60.0
    assert abs(float(out["cbf"].mean()) - 60.0) < 4 * sigma / np.sqrt(cbf.size)
    assert abs(float(out["cbf"].std()) / sigma - 1) < 0.15


def test_asl_cbf_recovers_the_twins_flow():
    from dataclasses import replace

    from _patient import render
    from spectramr_io import patient_twin as pt
    from spectramr_io import tissue_flow as tf
    from spectramr_io.tissue_ops import tissue_mask

    maps = replace(render(pt.PatientSpec("brain", "healthy", 3)), field_t=3.0)
    control, label = tf.asl_pair(maps, label_s=1.8, delay_s=2.0)
    series = torch.stack([control.pd, label.pd]).to(torch.complex64)
    out = solvers.solve(
        "asl_cbf",
        series,
        arrays={"label": torch.tensor([1.0, -1.0]), "m0": control.pd.float()},
        labelling="pcasl",
        tau=1.8,
        delay=2.0,
        t1_blood=tf.T1_BLOOD[3.0],
    ).outputs
    for name, want in (("cortical_grey", 60.0), ("white_matter", 22.0)):
        got = out["cbf"][tissue_mask(maps, name)]
        assert abs(float(got.median()) - want) < 0.05, name


def test_buxton_model_is_the_convolution_and_recovers(solve):
    rng = np.random.default_rng(2)
    cbf, att = rng.uniform(20, 90, 24), rng.uniform(0.6, 1.8, 24)
    m0 = rng.uniform(800, 1200, 24)
    y = np.stack([buxton(c, a, m, PLDS) for c, a, m in zip(cbf, att, m0, strict=True)], 1)[:, None]
    arrays = {"delay": PLDS, "m0": m0[None].astype(np.float32)}
    kw = {"labelling": "pcasl", "tau": TAU, "t1_blood": T1B, "t1_tissue": T1T}
    out = solve("asl_buxton", y, arrays, **kw)
    assert (out["valid"] == 1).all(), out["reason"]
    np.testing.assert_allclose(out["cbf"][0], cbf, rtol=2e-3)
    np.testing.assert_allclose(out["att"][0], att, rtol=2e-3)


def test_buxton_noisy_is_scipy(solve):
    rng = np.random.default_rng(3)
    n = 60
    cbf, att = rng.uniform(30, 80, n), rng.uniform(0.7, 1.6, n)
    m0 = np.full(n, 1000.0)
    clean = np.stack([buxton(c, a, m, PLDS) for c, a, m in zip(cbf, att, m0, strict=True)], 1)
    y = (clean + rng.normal(0, 0.05 * clean.max(), clean.shape)).astype(np.float32)
    arrays = {"delay": PLDS, "m0": m0[None].astype(np.float32)}
    kw = {"labelling": "pcasl", "tau": TAU, "t1_blood": T1B, "t1_tissue": T1T}
    out = solve("asl_buxton", y[:, None], arrays, **kw)
    ok = out["valid"][0] == 1
    assert ok.mean() > 0.9
    assert np.median(np.abs(out["cbf"][0][ok] / cbf[ok] - 1)) < 0.1
    for v in np.flatnonzero(ok)[:20]:

        def res(p, v=v):
            return buxton(p[0], p[1], 1000.0, PLDS) - y[:, v]

        ours = [out["cbf"][0][v], out["att"][0][v]]
        fit = optimize.least_squares(res, ours, x_scale="jac", diff_step=1e-4)
        assert (res(ours) ** 2).sum() / 2 <= fit.cost * 1.001, v


def test_mtr(solve):
    s0 = np.array([[100.0, 80.0, 0.0]])
    y = np.stack([s0, 0.6 * s0])
    out = solve("mtr", y, {})
    np.testing.assert_allclose(out["mtr"][0, :2], 40.0, rtol=1e-6)
    assert out["valid"].tolist() == [[1.0, 1.0, 0.0]]


def test_mtsat_inverts_helms(solve):
    """Signals of the small-angle equation Helms inverts, then Ernst with an MT pulse."""
    a = np.radians([6.0, 20.0, 6.0])
    tr = np.array([25.0, 18.0, 25.0]) * 1e-3
    r1, delta, amp = 1.0, 0.02, 1000.0
    b1 = np.array([[1.0, 0.9, 1.15]])
    d = np.array([0.0, 0.0, delta])[:, None, None]
    ab = a[:, None, None] * b1[None]
    y = amp * ab * r1 * tr[:, None, None] / (ab**2 / 2 + d + r1 * tr[:, None, None])
    arrays = {
        "flip_angle": np.array([6, 20, 6], np.float32),
        "tr": np.array([25, 18, 25], np.float32),
        "b1": b1.astype(np.float32),
    }
    out = solve("mtsat", y, arrays)
    np.testing.assert_allclose(out["mtsat"], 100 * delta, rtol=1e-4)
    np.testing.assert_allclose(out["r1"], r1, rtol=1e-4)
    np.testing.assert_allclose(out["amplitude"], amp, rtol=1e-4)
    e = np.exp(-r1 * tr)[:, None, None]
    ernst = amp * np.sin(ab) * (1 - e) * (1 - d) / (1 - (1 - d) * np.cos(ab) * e)
    out = solve("mtsat", ernst, arrays)
    assert np.abs(out["mtsat"] / (100 * delta) - 1).max() < 0.03
    assert np.abs(out["r1"] / r1 - 1).max() < 0.02


def z_spectrum(offsets, shift, pools):
    """``pools``: (amplitude, width, centre from water); offsets beyond 100 ppm are S0."""
    z = np.ones((len(offsets), len(shift)))
    for a, w, c in pools:
        z -= a / (1 + 4 * ((offsets[:, None] - shift - c) / w) ** 2)
    z[np.abs(offsets) >= 100] = 1.0
    return z


def test_wassr_finds_the_water_line(solve):
    rng = np.random.default_rng(4)
    shift = rng.uniform(-1.5, 1.5, 30)
    y = 500 * z_spectrum(OFFSETS, shift, [(0.9, 1.2, 0.0)])
    out = solve("wassr", y[:, None], {"offsets": OFFSETS})
    assert (out["valid"] == 1).all()
    np.testing.assert_allclose(out["shift"][0], shift, atol=1e-4)
    np.testing.assert_allclose(out["depth"][0], 0.9, rtol=1e-4)
    noisy = y + rng.normal(0, 5.0, y.shape)
    out = solve("wassr", noisy[:, None], {"offsets": OFFSETS}, max_residual=0.3)
    assert (out["valid"] == 1).all()
    assert np.abs(out["shift"][0] - shift).max() < 0.05


def test_cest_lorentzian_recovers_and_is_scipy(solve):
    rng = np.random.default_rng(5)
    n = 40
    truth = {
        "shift": rng.uniform(-0.4, 0.4, n),
        "water": rng.uniform(0.7, 0.9, n),
        "water_width": rng.uniform(1.2, 2.0, n),
        "amide": rng.uniform(0.04, 0.12, n),
        "amide_width": rng.uniform(1.0, 2.0, n),
        "noe": rng.uniform(0.05, 0.15, n),
        "noe_width": rng.uniform(2.0, 3.5, n),
    }

    def spectrum(p):
        d, a, w, b, x, c, y = p
        return z_spectrum(OFFSETS, d, [(a, w, 0.0), (b, x, 3.5), (c, y, -3.5)])

    y = spectrum([truth[k] for k in truth])
    out = solve("cest_lorentzian", y[:, None], {"offsets": OFFSETS})
    assert (out["valid"] == 1).all(), out["reason"]
    for name, want in truth.items():
        np.testing.assert_allclose(out[name][0], want, atol=2e-3, err_msg=name)
    noisy = y + rng.normal(0, 0.005, y.shape)
    out = solve("cest_lorentzian", noisy[:, None], {"offsets": OFFSETS})
    ok = out["valid"][0] == 1
    assert ok.mean() > 0.9
    keep = np.abs(OFFSETS) < 100
    s0 = noisy[0].astype(np.float32)
    for v in np.flatnonzero(ok)[:8]:

        def res(p, v=v):
            return spectrum([np.array([q]) for q in p])[keep, 0] - noisy[keep, v] / s0[v]

        ours = [out[k][0][v] for k in truth]
        fit = optimize.least_squares(res, ours, x_scale="jac")
        assert (res(ours) ** 2).sum() / 2 <= fit.cost * 1.001, v


def test_cest_asym_corrects_the_shift(solve):
    shift = np.array([-0.5, 0.0, 0.7])
    pools = [(0.8, 1.5, 0.0), (0.1, 1.5, 3.5)]
    y = z_spectrum(OFFSETS, shift, pools)
    out = solve(
        "cest_asym",
        y[:, None],
        {"offsets": OFFSETS, "shift": shift[None].astype(np.float32)},
        offset=3.5,
    )
    line = lambda o: z_spectrum(np.array([o]), np.zeros(1), pools)[0, 0]  # noqa: E731
    assert (out["valid"] == 1).all()
    np.testing.assert_allclose(out["mtr_asym"][0], line(-3.5) - line(3.5), atol=5e-3)
    raw = solve("cest_asym", y[:, None], {"offsets": OFFSETS}, offset=3.5)
    assert np.abs(raw["mtr_asym"][0] - (line(-3.5) - line(3.5)))[[0, 2]].min() > 0.02
    out = solve("cest_asym", y[:, None], {"offsets": OFFSETS}, offset=7.0)
    assert (out["valid"] == 0).all()


def test_prf_temperature_and_drift(solve):
    rng = np.random.default_rng(6)
    h, w, te, b0 = 12, 16, 10.0, 3.0
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    hot = np.exp(-(xx**2 + yy**2) / 0.05)
    frames = np.arange(5)[:, None, None]
    heat = 8.0 * frames * hot
    drift = frames * (0.4 + 0.3 * xx - 0.2 * yy)
    turn = 2 * np.pi * 42.577478518e6 * b0 * -0.01e-6 * te * 1e-3
    coil_phase = rng.uniform(-3, 3, (3, 1, 1))
    y = np.exp(1j * (turn * (heat + drift)[:, None] + coil_phase[None]))
    y = (y * rng.uniform(1, 2, (3, 1, 1))[None]).astype(np.complex64)
    out = solve("prf_temperature", y, {}, te=te, b0=b0)
    assert (out["valid"] == 1).all()
    np.testing.assert_allclose(out["temperature"], heat + drift, atol=1e-4)
    reference = torch.from_numpy(hot < 1e-4)
    temp = torch.from_numpy(out["temperature"])
    fixed = thermometry.correct_drift(temp, reference)
    assert float((fixed - torch.from_numpy(heat).float()).abs().max()) < 0.05
    temp[2, 0, 3] = torch.nan
    kept = torch.isfinite(temp)
    gap = thermometry.correct_drift(temp, reference)
    assert (torch.isnan(gap) == ~kept).all()
    assert float((gap - fixed)[kept].abs().max()) < 1e-3
    noisy = y + 0.01 * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
    out = solve("prf_temperature", noisy.astype(np.complex64), {}, te=te, b0=b0)
    assert np.abs(out["temperature"] - heat - drift).std() < 1.0


@pytest.mark.parametrize("device", DEVICES)
def test_drift_refusals(device):
    t = torch.zeros(2, 4, 4, device=device)
    with pytest.raises(ValueError, match="order"):
        thermometry.correct_drift(t, torch.ones(4, 4, device=device), order=4)
    with pytest.raises(ValueError, match="mask"):
        thermometry.correct_drift(t, torch.zeros(4, 4, device=device))
