"""Smoothing, F contrasts, the mixed-effects group model and the sign-flip test, against numpy and
scipy, and their false positive rates on null data."""

import itertools

import numpy as np
import pytest
import torch
from scipy import ndimage, optimize, stats
from spectramr_io.fmri import (
    f_to_p,
    fit_glm,
    fit_group,
    sign_flip_test,
    smooth,
)
from spectramr_io.spatial import Grid

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def grid(size, mm=(2.0, 3.0, 4.0)):
    return Grid.from_affine(np.diag([*mm, 1.0]), size)


@pytest.mark.parametrize("device", DEVICES)
def test_smoothing_has_the_width_asked_for(device):
    point = torch.zeros((41, 31, 25), device=device)
    point[20, 15, 12] = 1
    out = smooth(point, grid(point.shape), 8.0).cpu().numpy()
    assert out.sum() == pytest.approx(1, abs=1e-5)
    for axis, mm in enumerate((2.0, 3.0, 4.0)):
        line = out.sum(tuple(a for a in range(3) if a != axis))
        at = (np.arange(len(line)) - line.argmax()) * mm
        assert np.sqrt((line * at**2).sum() * 8 * np.log(2)) == pytest.approx(8, rel=0.01)


@pytest.mark.parametrize("device", DEVICES)
def test_smoothing_in_a_mask_uses_the_mask_alone(device):
    x = torch.full((12, 10, 8, 3), 5.0, device=device)
    mask = torch.zeros((12, 10, 8), dtype=torch.bool, device=device)
    mask[2:9, 3:8, 1:6] = True
    x[~mask] = 1e6
    out = smooth(x, grid(mask.shape), 7.0, mask=mask)
    assert torch.allclose(out[mask], torch.tensor(5.0, device=device), rtol=1e-5)
    assert not out[~mask].any()
    x = torch.randn(x.shape, device=device)
    both = smooth(x, grid(mask.shape), 7.0)
    assert torch.allclose(both[..., 1], smooth(x[..., 1], grid(mask.shape), 7.0))
    with pytest.raises(ValueError, match="positive width"):
        smooth(x, grid(mask.shape), 0.0)
    with pytest.raises(ValueError, match="voxels"):
        smooth(x[1:], grid(mask.shape), 5.0)


@pytest.mark.parametrize("dof", [(1, 1), (1, 9), (3, 12), (5, 300)])
def test_f_tail_matches_scipy(dof):
    f = np.array([0.0, 1e-3, 0.4, 1.0, 3.0, 20.0, 400.0])
    np.testing.assert_allclose(f_to_p(torch.as_tensor(f), dof), stats.f.sf(f, *dof), rtol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_f_contrast_is_the_test_of_nested_models(device):
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((40, 4)), rng.standard_normal((9, 40))
    y[:4] += x[:, 1] * 0.7
    fit = fit_glm(torch.as_tensor(y, device=device), x, noise="ols")
    got = fit.f_contrast([{"column1": 1}, {"column2": 1, "column0": 0}])

    def rss(m):
        return ((y.T - m @ np.linalg.lstsq(m, y.T, rcond=None)[0]) ** 2).sum(0)

    f = (rss(x[:, [0, 3]]) - rss(x)) / 2 / (rss(x) / 36)
    assert got.dof == (2, 36)
    np.testing.assert_allclose(got.f.cpu(), f, rtol=1e-8)
    np.testing.assert_allclose(got.p.cpu(), stats.f.sf(f, 2, 36), rtol=1e-8)
    np.testing.assert_allclose(got.z.cpu(), stats.norm.isf(stats.f.sf(f, 2, 36)), rtol=1e-6)
    for a, b in zip(fit.statistic({"column1": 1}), ("effect", "variance", "t"), strict=True):
        assert torch.equal(a, getattr(fit.contrast({"column1": 1}), b))
    one, t = fit.f_contrast([{"column1": 2}]), fit.contrast({"column1": 1})
    np.testing.assert_allclose(one.f.cpu(), t.t.cpu() ** 2, rtol=1e-9)
    np.testing.assert_allclose(one.p.cpu(), t.p.cpu(), rtol=1e-8)
    with pytest.raises(ValueError, match="not independent"):
        fit.f_contrast([{"column1": 1}, {"column1": 2}])


def test_f_contrast_under_ar1_rejects_at_its_level():
    rng = np.random.default_rng(2)
    e = rng.standard_normal((20_000, 260))
    for t in range(1, 260):
        e[:, t] += 0.4 * e[:, t - 1]
    x = np.stack([np.sin(np.arange(200) / k) for k in (5, 9, 14)] + [np.ones(200)], 1)
    got = fit_glm(torch.as_tensor(e[:, 60:]), x).f_contrast(np.eye(4)[:3])
    assert 0.043 < float((got.p < 0.05).double().mean()) < 0.060


def subjects(voxels, n, tau, seed, mean=0.0):
    rng = np.random.default_rng(seed)
    within = rng.uniform(0.2, 1, (voxels, n)) * np.where(np.arange(n) % 3 == 0, 6, 1)
    return mean + rng.standard_normal((voxels, n)) * np.sqrt(within + tau**2), within


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_effects_match_a_root_finder(device):
    y, v = subjects(30, 11, 0.8, 3, mean=1.0)
    x = np.stack([np.ones(11), np.arange(11) % 2], 1)
    got = fit_group(torch.as_tensor(y, device=device), torch.as_tensor(v, device=device), design=x)
    t = got.contrast({"column1": 1}).t.cpu().numpy()
    f = got.f_contrast(np.eye(2)).f.cpu().numpy()
    zero = 0
    for i in range(len(y)):

        def fit(tau2, i=i):
            w = np.diag(1 / (v[i] + tau2))
            cov = np.linalg.inv(x.T @ w @ x)
            beta = cov @ x.T @ w @ y[i]
            r = y[i] - x @ beta
            return beta, cov, r @ w @ r

        tau2 = optimize.brentq(lambda s: fit(s)[2] - 9, 0, 1e3, xtol=1e-13) if fit(0)[2] > 9 else 0
        zero += tau2 == 0
        beta, cov, q = fit(tau2)
        cov = cov * max(q / 9, 1)
        assert float(got.tau2[i]) == pytest.approx(tau2, rel=1e-6, abs=1e-9)
        assert t[i] == pytest.approx(beta[1] / np.sqrt(cov[1, 1]), rel=1e-6)
        assert f[i] == pytest.approx(beta @ np.linalg.solve(cov, beta) / 2, rel=1e-6)
    assert 0 < zero < 30  # both cases were met


@pytest.mark.parametrize("tau", [0.0, 0.5, 30.0])
def test_mixed_effects_reject_at_their_level_and_gain_power(tau):
    y, v = (torch.as_tensor(a) for a in subjects(20_000, 14, tau, 4))
    rate = float((fit_group(y, v).contrast({"mean": 1}).p < 0.05).double().mean())
    assert 0.02 < rate < 0.06, rate
    if tau == 0.5:
        found = [
            float((fit.contrast({"mean": 1}).p < 0.05).double().mean())
            for fit in (fit_group(y + 0.9, v), fit_group(y + 0.9))
        ]
        assert found[0] > found[1] + 0.1, found


def test_a_group_without_variances_is_a_one_sample_t_test():
    y, v = subjects(50, 9, 1.0, 5, mean=0.4)
    got = fit_group(torch.as_tensor(y)).contrast({"mean": 1})
    want = stats.ttest_1samp(y, 0, axis=1)
    np.testing.assert_allclose(got.t, want.statistic, rtol=1e-9)
    np.testing.assert_allclose(got.p, want.pvalue, rtol=1e-8)
    y[3, 2], v[4, 1] = np.nan, 0
    gone = fit_group(torch.as_tensor(y), torch.as_tensor(v)).contrast({"mean": 1})
    assert gone.t[3] == gone.t[4] == 0 and gone.p[3] == gone.p[4] == 1 and gone.t[5] != 0
    with pytest.raises(ValueError, match="rank deficient"):
        fit_group(torch.as_tensor(y), torch.as_tensor(v), design=np.ones((9, 2)))


@pytest.mark.parametrize("device", DEVICES)
def test_sign_flips_match_a_plain_loop(device):
    rng = np.random.default_rng(6)
    y = ndimage.gaussian_filter(rng.standard_normal((9, 8, 7, 6)), (1, 1, 1, 0)) * 5
    y[2:6, 2:6, 2:5] += 1.0
    mask = rng.uniform(size=(9, 8, 7)) > 0.1
    got = sign_flip_test(
        torch.as_tensor(y, device=device), mask=torch.as_tensor(mask, device=device), cluster_t=2.5
    )
    tops, sizes = [], []

    def clusters(t):
        out = np.zeros(t.shape)
        for side in (t, -t):
            label, count = ndimage.label(side > 2.5)
            for k in range(1, count + 1):
                out[label == k] = (label == k).sum()
        return out

    for rest in itertools.product((1, -1), repeat=5):
        t = np.where(mask, stats.ttest_1samp(y * np.array((1, *rest)), 0, axis=-1).statistic, 0)
        if set(rest) == {1}:
            seen = t
        tops.append(np.abs(t).max())
        sizes.append(clusters(t).max())
    assert got.choices == 32
    np.testing.assert_allclose(got.t.cpu(), seen, rtol=1e-8, atol=1e-12)
    want = (np.array(tops) >= np.abs(seen)[..., None] * (1 - 1e-9)).mean(-1)
    np.testing.assert_array_equal(got.p_voxel.cpu(), np.where(mask, want, 1))
    size = clusters(seen)
    want = np.where(size > 0, (np.array(sizes) >= size[..., None]).mean(-1), 1)
    np.testing.assert_array_equal(got.p_cluster.cpu(), want)
    assert (size > 0).any() and want.min() < 0.1


def test_family_wise_rates_on_null_volumes():
    """In 200 null studies of 12 subjects a 0.05 level may name a voxel or cluster in about 10."""
    rng = np.random.default_rng(7)
    hits = np.zeros(2)
    for _ in range(200):
        y = ndimage.gaussian_filter(rng.standard_normal((8, 8, 8, 12)), (1, 1, 1, 0))
        got = sign_flip_test(torch.as_tensor(y), cluster_t=2.2, permutations=200, seed=1)
        assert got.choices == 200
        hits += [float(got.p_voxel.min()) <= 0.05, float(got.p_cluster.min()) <= 0.05]
    assert (hits >= 2).all() and (hits <= 20).all(), hits


def test_sign_flip_refusals():
    y = torch.randn(4, 4, 4, 5)
    with pytest.raises(ValueError, match="two or more subjects"):
        sign_flip_test(y[..., :1])
    with pytest.raises(ValueError, match="not empty"):
        sign_flip_test(y, mask=torch.zeros(4, 4, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="positive"):
        sign_flip_test(y, cluster_t=0)
    y[0, 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="not finite"):
        sign_flip_test(y)
