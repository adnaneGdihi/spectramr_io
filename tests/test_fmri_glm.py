"""The first-level GLM against numpy and scipy, its false positive rate on null AR(1) noise, and
the activation of a functional-twin series recovered."""

import numpy as np
import pytest
import torch
from scipy import linalg, stats
from spectramr_io.fmri import (
    bonferroni_threshold,
    correct_slice_timing,
    design_matrix,
    fdr_threshold,
    fit_glm,
    t_to_p,
)
from spectramr_io.fmri.thresholds import t_to_z
from spectramr_io.functional_paradigm import HRF, Events, blocks

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
TR = 2.0


def ar1(voxels, n, rho, seed):
    e = np.random.default_rng(seed).standard_normal((voxels, n + 100))
    for t in range(1, n + 100):
        e[:, t] += rho * e[:, t - 1]
    return e[:, 100:]


def model(n=120, **kw):
    conditions = {"a": blocks(on_s=16, off_s=16, count=7), "b": Events((10.0, 130.0), (2.0, 2.0))}
    return design_matrix(conditions, np.arange(n) * TR, **kw)


def test_design_columns():
    d = model(confounds=np.arange(120.0), confound_names=("trend",))
    assert d.names[:3] == ("a", "b", "trend") and d.names[-1] == "constant"
    assert d.names.count("drift3") == 1 and "drift4" not in d.names  # 240 s run, 128 s cutoff
    assert model(high_pass_s=None).matrix.shape == (120, 3)
    with pytest.raises(ValueError, match="even steps"):
        design_matrix({}, [0.0, 2.0, 5.0])


@pytest.mark.parametrize("device", DEVICES)
def test_ols_matches_lstsq(device):
    d, y = model(), ar1(20, 120, 0.3, 1) + 100
    fit = fit_glm(torch.as_tensor(y, device=device), d, noise="ols")
    got = fit.contrast({"a": 1, "b": -1})
    x = d.matrix
    c = np.zeros(x.shape[1])
    c[:2] = 1, -1
    beta = np.linalg.lstsq(x, y.T, rcond=None)[0]
    dof = len(x) - x.shape[1]
    s2 = ((y.T - x @ beta) ** 2).sum(0) / dof
    t = (c @ beta) / np.sqrt(s2 * (c @ np.linalg.solve(x.T @ x, c)))
    assert got.dof == dof
    np.testing.assert_allclose(fit.beta.cpu().numpy(), beta.T, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(got.t.cpu().numpy(), t, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(got.p.cpu().numpy(), 2 * stats.t.sf(np.abs(t), dof), rtol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_ar1_matches_generalised_least_squares(device):
    d, y = model(), ar1(6, 120, 0.5, 2) + 100
    fit = fit_glm(torch.as_tensor(y, device=device), d)
    got = fit.contrast({"a": 1})
    x = d.matrix
    for v in range(len(y)):
        rho = float(fit.rho[v])
        inverse = np.linalg.inv(linalg.toeplitz(rho ** np.arange(120)) / (1 - rho**2))
        info = x.T @ inverse @ x
        beta = np.linalg.solve(info, x.T @ inverse @ y[v])
        r = y[v] - x @ beta
        s2 = r @ inverse @ r / (120 - x.shape[1])
        t = beta[0] / np.sqrt(s2 * np.linalg.inv(info)[0, 0])
        assert float(got.t[v]) == pytest.approx(t, rel=1e-7)
    assert abs(float(fit.rho.mean()) - 0.5) < 0.1


@pytest.mark.parametrize("rho", [0.0, 0.4])
def test_false_positive_rate_on_null_noise(rho):
    d, y = model(200), torch.as_tensor(ar1(20_000, 200, rho, 3))
    rate = {}
    for noise in ("ar1", "ols"):
        p = fit_glm(y, d, noise=noise).contrast({"a": 1}).p
        rate[noise] = (float((p < 0.05).double().mean()), float((p < 0.001).double().mean()))
    assert 0.043 < rate["ar1"][0] < 0.058 and rate["ar1"][1] < 0.0018, rate
    if rho:
        assert rate["ols"][0] > 0.09, rate
    print(rho, rate)


def test_mask_constant_voxels_and_refusals():
    y = torch.as_tensor(ar1(4, 120, 0.2, 4)).reshape(2, 2, 120)
    y[0, 0] = 7.0
    mask = torch.tensor([[True, True], [False, True]])
    got = fit_glm(y, model(), mask=mask).contrast({"a": 1})
    assert float(got.t[0, 0]) == 0 and float(got.p[0, 0]) == 1
    assert float(got.t[1, 0]) == 0 and float(got.p[1, 0]) == 1 and float(got.t[0, 1]) != 0
    fit = fit_glm(y, model())
    with pytest.raises(ValueError, match="unknown columns"):
        fit.contrast({"c": 1})
    with pytest.raises(ValueError, match="not all zero"):
        fit.contrast({"a": 0})
    with pytest.raises(ValueError, match="unknown noise"):
        fit_glm(y, model(), noise="ar2")
    with pytest.raises(ValueError, match="rank deficient"):
        fit_glm(y, np.ones((120, 2)))


@pytest.mark.parametrize("dof", [1, 3, 12, 150, 2000])
def test_tail_probabilities_match_scipy(dof):
    t = np.array([0.0, 1e-4, 0.3, 1.0, 2.5, 5.0, 12.0, 40.0, -3.0])
    got = t_to_p(torch.as_tensor(t), dof).numpy()
    want = 2 * stats.t.sf(np.abs(t), dof)
    np.testing.assert_allclose(got, want, rtol=1e-9)
    z = t_to_z(torch.as_tensor(t), dof).numpy()
    np.testing.assert_allclose(z, np.sign(t) * stats.norm.isf(want / 2), rtol=1e-8, atol=1e-8)


def test_thresholds():
    p = torch.as_tensor(np.random.default_rng(5).uniform(size=2000))
    p[:100] /= 1000
    want = stats.false_discovery_control(p.numpy()) <= 0.05
    got = fdr_threshold(p, 0.05)
    np.testing.assert_array_equal(got.significant.numpy(), want)
    assert got.p_threshold == float(p[got.significant].max())
    assert torch.equal(bonferroni_threshold(p, 0.05).significant, p <= 0.05 / 2000)
    none = fdr_threshold(torch.ones(10, dtype=torch.float64))
    assert not none.significant.any() and none.p_threshold == 0
    with pytest.raises(ValueError, match="level"):
        fdr_threshold(p, 1.0)


@pytest.mark.parametrize("device", DEVICES)
def test_activation_of_a_functional_twin_series_is_recovered(device):
    from spectramr_io import patient_twin as pt
    from spectramr_io.functional_regions import FunctionalSpec
    from spectramr_io.functional_series import FunctionalProtocol, functional_series
    from spectramr_io.patient_volume import render_volume
    from spectramr_io.scanner_twin import ScannerCondition

    spec = pt.PatientSpec("brain", "healthy", 3)
    maps = render_volume(
        spec, matrix=32, fov_mm=224, slices=1, slice_mm=5.0, field_t=3.0, device=device
    )
    h, w = maps[0].pd.shape  # the region masks are on the oversampled grid
    patch = torch.zeros((1, 1, h, w), dtype=torch.bool, device=device)
    patch[..., h // 2 - 8 : h // 2 + 8, w // 4 : w // 4 + 16] = True
    task = blocks(on_s=16, off_s=16, count=3)
    run = functional_series(
        maps,
        ScannerCondition(3.0, n_coils=2, coil_seed=1),
        FunctionalProtocol(48, matrix=(32, 32), dwell_us=8.0, tr_s=2.0, te_ms=30.0),
        FunctionalSpec(task, seed=1, masks=patch, hrf=HRF(spread=0.0), amplitude_per_s=1.0),
        noise_seed=2,
    )
    series = run.magnitude().movedim(0, -1)  # (slice, ny, nx, T)
    times = run.slice_times_s[:, 0]
    series = correct_slice_timing(series, [0.0], 2.0, slice_axis=0, reference_s=0.0)
    design = design_matrix({"task": task}, times + 0.030)
    np.testing.assert_allclose(design.matrix[:, 0], run.design[:, 0, 0].cpu().numpy(), atol=1e-6)
    brain = series.mean(-1) > 0.2 * series.mean(-1).max()
    fit = fit_glm(series, design, mask=brain)
    got = fit.contrast({"task": 1})
    found = fdr_threshold(got.p, 0.05, mask=brain).significant & (got.t > 0)
    active = run.activation & brain
    core = active.clone()
    for shift, dim in ((1, 1), (-1, 1), (1, 2), (-1, 2)):
        core &= torch.roll(active, shift, dim)
    hit = float(found[active].double().mean())
    false = float(found[brain & ~active].double().mean())
    change = got.effect / fit.beta[..., design.names.index("constant")]
    middle = float(change[core].median())
    print(
        "voxels", int(active.sum()), int(core.sum()), "hit", hit, "false", false, "change", middle
    )
    assert int(active.sum()) >= 40 and hit > 0.8 and false < 0.08
    assert middle == pytest.approx(np.expm1(0.030 * 1.0), rel=0.25)
