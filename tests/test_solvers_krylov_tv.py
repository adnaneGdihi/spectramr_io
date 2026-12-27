"""``solver:spdhg_tv_sense`` and the Douglas-Rachford and SDMM options of ``tv_sense_admm`` against
float64 references over explicit matrices, written from the papers."""

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _krylov_problems import D, N, clip, length, peak_of
from _prior_problems import flat, off, problem, system
from _solver_problems import line_mask, m4raw
from spectramr_io import solvers


@pytest.fixture(scope="module")
def case():
    k, mask, maps, _ = problem()
    a, y = system(k, mask, maps)
    return k, {"mask": mask, "maps": maps}, a, y


def tv_value(x, a, y, lam):
    return 0.5 * np.linalg.norm(a @ x - y) ** 2 + lam * length(D @ x).sum()


def pdhg(a, y, lam, sigma, top, steps):
    """PDHG with the extrapolation in the dual (Chambolle et al. 2018, every block at p = 1)."""
    tau = 0.99 / (sigma * (top + 8))
    x, u, v = np.zeros(N * N, complex), np.zeros_like(y), np.zeros(2 * N * N, complex)
    bar = np.zeros_like(x)
    for _ in range(steps):
        x = x - tau * bar
        up, vp = (u + sigma * (a @ x - y)) / (1 + sigma), clip(v + sigma * D @ x, lam)
        z = a.conj().T @ up + D.T @ vp
        bar = z + a.conj().T @ (up - u) + D.T @ (vp - v)
        u, v = up, vp
    return x


def test_spdhg_over_all_blocks_is_pdhg(case):
    k, given, a, y = case
    kw: dict[str, Any] = {"lam": 0.02, "order": "all", "seed": 0, "sigma": 0.5, "tol": 0.0}
    r = solvers.solve("spdhg_tv_sense", k, max_iter=12, **kw, **given)
    top = float(r.info["lipschitz"][0])
    want = pdhg(a, y, 0.02 * peak_of(a, y), 0.5, top, 12)
    wrong = pdhg(a, y, 0.02 * peak_of(a, y), 0.5, top, 13)
    x = flat(r.image)
    print(f"spdhg all: {off(x, want):.1e}; one step more {off(wrong, want):.1e}")
    assert off(x, want) < 5e-6 and off(wrong, want) > 1e-3


def admm_minimum(a, y, lam, steps=20000):
    """The minimiser of the total-variation problem, by float64 ADMM with exact inner solves."""
    rho = 0.1
    inverse = np.linalg.inv(a.conj().T @ a + rho * D.T @ D)
    z = w = np.zeros(2 * N * N, complex)
    for _ in range(steps):
        x = inverse @ (a.conj().T @ y + rho * D.T @ (z - w))
        q = D @ x + w
        w = clip(q, lam / rho)
        z = q - w
    return x


@pytest.fixture(scope="module")
def tv_minimum(case):
    *_, a, y = case
    return admm_minimum(a, y, 0.02 * peak_of(a, y))


@pytest.mark.parametrize("blocks", [None, 2])
def test_spdhg_reaches_the_minimum_from_every_seed(case, tv_minimum, blocks):
    k, given, a, y = case
    kw: dict[str, Any] = {"lam": 0.02, "blocks": blocks} | given
    early = [solvers.solve("spdhg_tv_sense", k, seed=s, max_iter=5, **kw).image for s in (0, 0, 1)]
    assert torch.equal(early[0], early[1]) and not torch.equal(early[0], early[2])
    low = tv_value(tv_minimum, a, y, 0.02 * peak_of(a, y))
    for seed in (0, 1):
        r = solvers.solve("spdhg_tv_sense", k, seed=seed, max_iter=6000, tol=1e-5, **kw)
        x = flat(r.image)
        value = tv_value(x, a, y, 0.02 * peak_of(a, y))
        print(f"spdhg blocks={blocks} seed={seed}: {off(x, tv_minimum):.1e}, {r.status()}")
        assert off(x, tv_minimum) < 5e-4 and abs(value / low - 1) < 1e-5


def douglas_rachford(a, y, lam, rho, relaxation, steps):
    """Douglas-Rachford on the dual, ``min f*(-D^T p) + (lam ||.||)*(p)``, from 0: ``x`` of each
    resolvent of ``f*``."""
    b = a.conj().T @ y
    inverse = np.linalg.inv(a.conj().T @ a + rho * D.T @ D)
    s = p = np.zeros(2 * N * N, complex)
    for _ in range(steps):
        v = 2 * p - s
        x = inverse @ (b - D.T @ v)
        s = s + relaxation * (v + rho * D @ x - p)
        p = clip(s, lam)
    return x


@pytest.mark.parametrize("relaxation", [1.0, 1.6, 0.7])
def test_relaxed_admm_is_douglas_rachford_on_the_dual(case, relaxation):
    k, given, a, y = case
    kw: dict[str, Any] = {"lam": 0.02, "rho": 0.2, "cg_iter": 60, "tol": 0.0, "max_iter": 7}
    r = solvers.solve("tv_sense_admm", k, relaxation=relaxation, **kw, **given)
    top, lam = float(r.info["lipschitz"][0]), 0.02 * peak_of(a, y)
    want = douglas_rachford(a, y, lam, 0.2 * top, relaxation, 7)
    wrong = douglas_rachford(a, y, lam, 0.2 * top, 1.3, 7)
    x = flat(r.image)
    print(f"DR {relaxation}: {off(x, want):.1e}; relaxation 1.3 {off(wrong, want):.1e}")
    assert off(x, want) < 1e-5 and off(wrong, want) > 1e-4


def sdmm(a, y, lam, rho, r, steps):
    """SDMM (Setzer, Steidl and Teuber 2010): both terms split, ``z_0 = A x`` with the penalty ``r`` and ``z_1 = D x`` with ``rho``."""
    inverse = np.linalg.inv(r * a.conj().T @ a + rho * D.T @ D)
    z0 = w0 = np.zeros_like(y)
    z1 = w1 = np.zeros(2 * N * N, complex)
    for _ in range(steps):
        x = inverse @ (r * a.conj().T @ (z0 - w0) + rho * D.T @ (z1 - w1))
        q0, q1 = a @ x + w0, D @ x + w1
        z0, w1 = (y + r * q0) / (1 + r), clip(q1, lam / rho)
        w0, z1 = q0 - z0, q1 - w1
    return x


@pytest.mark.parametrize("data_rho", [1.0, 0.5, 3.0])
def test_splitting_the_data_term_is_sdmm(case, tv_minimum, data_rho):
    k, given, a, y = case
    kw: dict[str, Any] = {"lam": 0.02, "rho": 0.2, "cg_iter": 80, "tol": 0.0} | given
    r = solvers.solve("tv_sense_admm", k, data_rho=data_rho, max_iter=6, **kw)
    top, lam = float(r.info["lipschitz"][0]), 0.02 * peak_of(a, y)
    want = sdmm(a, y, lam, 0.2 * top, data_rho, 6)
    plain = flat(solvers.solve("tv_sense_admm", k, max_iter=6, **kw).image)
    x = flat(r.image)
    print(f"SDMM {data_rho}: {off(x, want):.1e}; plain ADMM {off(plain, want):.1e} away")
    assert off(x, want) < 2e-5
    end = flat(solvers.solve("tv_sense_admm", k, data_rho=data_rho, max_iter=1500, **kw).image)
    assert off(end, tv_minimum) < 1e-4


def test_a_seed_is_required(case):
    k, given, *_ = case
    with pytest.raises(ValueError, match="seed"):
        solvers.solve("spdhg_tv_sense", k, lam=0.02, **given)


def test_m4raw():
    k, maps = m4raw()
    given: dict[str, Any] = {"mask": line_mask(256, 3, 20), "maps": maps, "max_iter": 400}
    tv: dict[str, Any] = {"lam": 0.002, "tol": 1e-4} | given
    low = float(solvers.solve("tv_sense_admm", k, **tv).info["objective"][0])
    r = solvers.solve("spdhg_tv_sense", k, seed=0, **tv)
    print(f"M4Raw spdhg: J/J_admm - 1 = {float(r.info['objective'][0]) / low - 1:.1e}")
    assert abs(float(r.info["objective"][0]) / low - 1) < 1e-3
