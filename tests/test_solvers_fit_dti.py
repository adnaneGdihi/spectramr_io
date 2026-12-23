"""``dti_wls`` against planted tensors and a NumPy weighted fit in float64, on the host and, where
there is one, the device."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from spectramr_io import solvers
from test_solvers_fit_lm import complex_noise
from test_solvers_fit_lm import solve as shared_solve

solve = shared_solve

# ---- diffusion tensor ----


def table(n=15, b=1000.0, seed=0):
    g = np.random.default_rng(seed).standard_normal((n, 3))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    g = np.concatenate([np.zeros((1, 3)), g]).astype(np.float32)
    return np.concatenate([[0.0], np.full(n, b)]).astype(np.float32), g


def tensors(n, seed=1, low=0.2e-3):
    rng = np.random.default_rng(seed)
    lam_true = np.sort(rng.uniform(low, 1.8e-3, (n, 3)), axis=1)[:, ::-1]
    q = np.linalg.qr(rng.standard_normal((n, 3, 3)))[0]
    return (q * lam_true[:, None]) @ q.transpose(0, 2, 1), lam_true, q


def signal(b, g, d, s0=100.0):
    g = g.astype(np.float64)
    return s0 * np.exp(-b.astype(np.float64)[:, None] * np.einsum("ei,vij,ej->ev", g, d, g))


def design(b, g):
    x, y, z = g.astype(np.float64).T
    b = b.astype(np.float64)
    cols = [x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z]
    return np.stack([np.ones_like(b)] + [-b * c for c in cols], 1)


def unpack(c):
    xx, yy, zz, xy, xz, yz = c
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def test_a_planted_tensor_is_recovered(solve):
    b, g = table()
    d, lam_true, q = tensors(500)
    r = solve("dti_wls", signal(b, g, d)[:, None], {"b_values": b, "directions": g})
    assert (r["valid"] == 1).all()
    md = lam_true.mean(1)
    fa = np.sqrt(1.5 * ((lam_true - md[:, None]) ** 2).sum(1) / (lam_true**2).sum(1))
    assert np.abs(r["eigenvalues"][:, 0].T - lam_true).max() <= 1e-7
    assert (
        np.abs(r["md"][0] - md).max() <= 1e-7 and np.abs(r["ad"][0] - lam_true[:, 0]).max() <= 1e-7
    )
    assert np.abs(r["rd"][0] - lam_true[:, 1:].mean(1)).max() <= 1e-7
    assert np.abs(r["fa"][0] - fa).max() <= 1e-4
    assert np.abs(r["s0"][0] / 100 - 1).max() <= 1e-5
    got = np.stack([unpack(c) for c in r["tensor"][:, 0].T])
    assert np.abs(got - d).max() <= 1e-7
    apart = lam_true[:, 0] - lam_true[:, 1] > 1e-4
    cos = np.abs((r["direction"][:, 0].T * q[:, :, 0]).sum(1))
    assert cos[apart].min() >= 1 - 1e-5


def test_dti_is_the_weighted_fit_of_numpy(solve):
    b, g = table(seed=2)
    d, _, _ = tensors(200, seed=3)
    s = signal(b, g, d)
    s = np.abs(s + complex_noise(np.random.default_rng(4), s.shape, 1.0)).astype(np.float32)
    r = solve("dti_wls", s[:, None], {"b_values": b, "directions": g})
    x = design(b, g)
    for v in range(200):
        z = np.log(s[:, v].astype(np.float64))
        w = s[:, v].astype(np.float64)
        for _ in range(2):
            c = np.linalg.lstsq(x * w[:, None], z * w, rcond=None)[0]
            w = np.exp(x @ c)
        lam = np.linalg.eigvalsh(unpack(c[1:]))[::-1]
        assert np.abs(r["eigenvalues"][:, 0, v] - lam).max() <= 1e-7, v
        assert r["valid"][0, v] == (lam[-1] >= 0), v


def test_a_negative_eigenvalue_is_reported_and_invalid(solve):
    b, g = table()
    d = np.diag([1.5e-3, 0.5e-3, -0.2e-3])[None]
    s = np.concatenate([signal(b, g, d), np.zeros((len(b), 1))], 1)[:, None]
    r = solve("dti_wls", s, {"b_values": b, "directions": g})
    assert r["valid"].tolist() == [[0, 0]]
    assert np.isclose(r["eigenvalues"][2, 0, 0], -0.2e-3, rtol=1e-3)
    assert np.isnan(r["md"][0, 1])


@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_dti_does_not_depend_on_the_scale(solve, scale):
    b, g = table()
    s = signal(b, g, tensors(100)[0])
    s = np.abs(s + complex_noise(np.random.default_rng(5), s.shape, 1.0))[:, None]
    a, c = (solve("dti_wls", s * f, {"b_values": b, "directions": g}) for f in (1.0, scale))
    assert (a["valid"] == c["valid"]).all()
    assert np.allclose(a["eigenvalues"], c["eigenvalues"], rtol=1e-4, atol=1e-8)
    assert np.allclose(a["s0"] * scale, c["s0"], rtol=1e-5)


def test_a_table_that_cannot_give_a_tensor_is_refused(solve):
    b, g = table(n=6)
    flat = g.copy()
    flat[:, 2] = 0
    flat[1:] /= np.linalg.norm(flat[1:], axis=1, keepdims=True)
    cases = [
        (b, flat, "non-collinear"),
        (b + 900, np.concatenate([g[1:2], g[1:]]), "b at most 1"),
        (b, g * 2, "length"),
    ]
    for b_, g_, match in cases:
        with pytest.raises(ValueError, match=match):
            solve("dti_wls", np.ones((7, 1, 2)), {"b_values": b_, "directions": g_})


def test_no_parameter_is_an_argument_of_solve():
    import inspect

    taken = set(inspect.signature(solvers.solve).parameters) - {"params"}
    for name in solvers.list_solvers():
        assert not taken & set(solvers.solver_meta(name)["parameters"]), name
