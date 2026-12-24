"""The wavelet rows of the Krylov lane (``lbfgs``, ``prox_newton_l1_wavelet_tv``,
``os_l1_wavelet``) against float64 references over explicit matrices, written from the papers."""

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
optimize = pytest.importorskip("scipy.optimize")
from _krylov_problems import D, N, length, peak_of
from _prior_problems import details, fista, flat, haar, off, problem, system
from _solver_problems import line_mask, m4raw
from spectramr_io import solvers

HAAR: dict[str, Any] = {"wavelet": "haar", "levels": 2}
PSI, DETAIL = haar(N, 2), details(N, 2)


@pytest.fixture(scope="module")
def case():
    k, mask, maps, _ = problem()
    a, y = system(k, mask, maps)
    return k, {"mask": mask, "maps": maps}, a, y


def soft(v, t):
    return v * np.maximum(1 - t / np.maximum(np.abs(v), 1e-300), 0)


def l1(v, t):
    """The prox of ``t ||D Psi .||_1``."""
    c = PSI @ v
    return PSI.T @ np.where(DETAIL > 0, soft(c, t), c)


def smoothed(a, y, lam, eps):
    """``(value, gradient)`` of the objective of ``nlcg`` and ``lbfgs``."""

    def value(x):
        c = PSI @ x
        return (
            0.5 * np.linalg.norm(a @ x - y) ** 2
            + lam * np.sqrt(np.abs(c[DETAIL > 0]) ** 2 + eps).sum()
        )

    def gradient(x):
        c = PSI @ x
        w = DETAIL / np.sqrt(np.abs(c) ** 2 + eps)
        return a.conj().T @ (a @ x - y) + lam * PSI.T @ (w * c)

    return value, gradient


def lbfgs(a, y, lam, eps, memory, steps):
    """Nocedal and Wright, algorithm 7.4, with the step of Labat and Idier."""
    x, pairs = a.conj().T @ y, []
    gradient = smoothed(a, y, lam, eps)[1]
    g = gradient(x)
    for _ in range(steps):
        d, kept = -g, []
        for s, u in reversed(pairs):
            rho = 1 / np.vdot(s, u).real
            alpha = rho * np.vdot(s, d).real
            d = d - alpha * u
            kept.append((s, u, rho, alpha))
        if pairs:
            s, u = pairs[-1]
            d = d * np.vdot(s, u).real / np.vdot(u, u).real
        for s, u, rho, alpha in reversed(kept):
            d = d + (alpha - rho * np.vdot(u, d).real) * s
        c, e = PSI @ x, PSI @ d
        w = DETAIL / np.sqrt(np.abs(c) ** 2 + eps)
        curve = np.linalg.norm(a @ d) ** 2 + lam * (w * np.abs(e) ** 2).sum()
        new = x - np.vdot(g, d).real / curve * d
        old, g = g, gradient(new)
        pairs = [*pairs, (new - x, g - old)][-memory:]
        x = new
    return x


@pytest.mark.parametrize("memory,steps", [(1, 6), (3, 8), (10, 8)])
def test_lbfgs_takes_the_two_loop_steps(case, memory, steps):
    k, given, a, y = case
    kw: dict[str, Any] = (
        {"lam": 0.02, "smoothing": 0.01, "tol": 0.0, "memory": memory} | HAAR | given
    )
    r = solvers.solve("lbfgs", k, max_iter=steps, **kw)
    peak = peak_of(a, y)
    eps = (0.01 * peak / float(r.info["lipschitz"][0])) ** 2
    want = lbfgs(a, y, 0.02 * peak, eps, memory, steps)
    wrong = lbfgs(a, y, 0.02 * peak, eps, memory + 1, steps)
    x = flat(r.image)
    print(f"lbfgs memory={memory}: {off(x, want):.1e}; one pair more {off(wrong, want):.1e}")
    assert off(x, want) < 1e-5 and (memory == 10 or off(wrong, want) > 1e-4)


def test_lbfgs_is_at_scipys_minimum(case):
    k, given, a, y = case
    kw: dict[str, Any] = (
        {"lam": 0.02, "smoothing": 1e-3, "max_iter": 2000, "tol": 1e-5} | HAAR | given
    )
    kw["check_every"] = 1
    r = solvers.solve("lbfgs", k, **kw)
    peak = peak_of(a, y)
    eps = (1e-3 * peak / float(r.info["lipschitz"][0])) ** 2
    value, gradient = smoothed(a, y, 0.02 * peak, eps)
    n = N * N

    def split(v):
        g = gradient(v[:n] + 1j * v[n:])
        return value(v[:n] + 1j * v[n:]), np.concatenate([g.real, g.imag])

    options: dict[str, Any] = {"maxiter": 20000, "maxfun": 40000, "ftol": 0, "gtol": 1e-9}
    v = optimize.minimize(split, np.zeros(2 * n), jac=True, method="L-BFGS-B", options=options).x
    want = v[:n] + 1j * v[n:]
    other = solvers.solve("nlcg", k, **kw)
    its = [int(q.info["iterations"][0]) for q in (r, other)]
    print(f"lbfgs: {off(flat(r.image), want):.1e} from SciPy, {its} iterations (lbfgs, nlcg)")
    assert off(flat(r.image), want) < 1e-4 and its[0] <= its[1]
    assert float(r.info["objective"][0]) == pytest.approx(value(want), rel=1e-5)


def newton_problem(case, lam, lam_tv, smoothing):
    """``(value, x)`` at the minimum of the proximal Newton row's objective, by restarted FISTA."""
    *_, a, y = case
    top = float(solvers.solve("cg_sense", case[0], **case[1]).info["lipschitz"][0])
    peak = peak_of(a, y)
    eps, lam, lam_tv = (smoothing * peak / top) ** 2, lam * peak, lam_tv * peak
    gram, b = a.conj().T @ a, a.conj().T @ y
    step = 1 / (np.linalg.eigvalsh(gram)[-1] + 8 * lam_tv / eps**0.5)

    def value(x):
        tv = np.sqrt(length(D @ x) ** 2 + eps).sum()
        w = np.abs((PSI @ x)[DETAIL > 0]).sum()
        return 0.5 * np.linalg.norm(a @ x - y) ** 2 + lam_tv * tv + lam * w

    x = z = b
    t = 1.0
    for _ in range(20000):
        u = D @ z
        g = gram @ z - b + lam_tv * D.T @ (u / np.tile(np.sqrt(length(u) ** 2 + eps), 2))
        new = l1(z - step * g, step * lam)
        if np.vdot(z - new, new - x).real > 0:
            t = 1.0
        after = (1 + (1 + 4 * t * t) ** 0.5) / 2
        z = new + (t - 1) / after * (new - x)
        x, t = new, after
    return value, x


def test_proximal_newton_is_at_the_minimum_and_never_rises(case):
    k, given, a, y = case
    kw: dict[str, Any] = (
        {"lam": 0.01, "lam_tv": 0.01, "smoothing": 0.01, "inner": 60} | HAAR | given
    )
    value, want = newton_problem(case, 0.01, 0.01, 0.01)
    r = solvers.solve("prox_newton_l1_wavelet_tv", k, max_iter=40, tol=3e-5, **kw)
    x = flat(r.image)
    print(f"prox_newton: {off(x, want):.1e} after {int(r.info['iterations'])}, {r.status()}")
    assert off(x, want) < 1e-4 and r.status() == ["converged"]
    assert float(r.info["objective"][0]) == pytest.approx(value(want), rel=1e-5)
    start, path = value(a.conj().T @ y), []
    for steps in range(1, 8):
        q = solvers.solve("prox_newton_l1_wavelet_tv", k, max_iter=steps, tol=0.0, **kw)
        path.append(value(flat(q.image)))
    print("prox_newton: above the minimum", [f"{v / path[-1] - 1:.1e}" for v in path])
    assert all(b <= a * (1 + 1e-6) for a, b in zip([start, *path], path, strict=False))
    # Without either term the minimiser is another.
    for part in ("lam", "lam_tv"):
        less: dict[str, Any] = kw | {part: 0.0}
        q = solvers.solve("prox_newton_l1_wavelet_tv", k, max_iter=20, **less)
        assert off(flat(q.image), want) > 1e-3, part


def ordered_subsets(a, y, lam, tops, steps):
    blocks = np.split(a, len(tops)), np.split(y, len(tops))
    x, step = a.conj().T @ y, 1 / (len(tops) * max(tops))
    for _ in range(steps):
        for part, data in zip(*blocks, strict=True):
            g = len(tops) * part.conj().T @ (part @ x - data)
            x = l1(x - step * g, step * lam)
    return x


def test_ordered_subsets_are_their_steps_and_saga_ends_at_the_minimum(case):
    k, given, a, y = case
    kw: dict[str, Any] = {"lam": 0.02, "seed": 0} | HAAR | given
    lam = 0.02 * peak_of(a, y)
    tops = given["maps"][0].abs().square().amax((-2, -1)).double().tolist()
    r = solvers.solve("os_l1_wavelet", k, correction="none", max_iter=4, tol=0.0, **kw)
    want = ordered_subsets(a, y, lam, tops, 4)
    low = fista(a, y, lambda v, t: l1(v, t * lam))
    long: dict[str, Any] = {"max_iter": 3000, "tol": 1e-5}
    stalled = solvers.solve("os_l1_wavelet", k, correction="none", **long, **kw)
    saga = solvers.solve("os_l1_wavelet", k, **long, **kw)
    ends = [off(flat(q.image), low) for q in (stalled, saga)]
    print(f"os steps {off(flat(r.image), want):.1e}; ends {ends}, {saga.status()}")
    assert off(flat(r.image), want) < 3e-6
    assert ends[1] < 5e-5 and ends[0] > 10 * ends[1] and saga.status() == ["converged"]


def test_one_subset_is_ista(case):
    k, given, *_ = case
    kw: dict[str, Any] = {"lam": 0.02, "max_iter": 20, "tol": 0.0} | HAAR | given
    one = solvers.solve("os_l1_wavelet", k, blocks=1, correction="none", seed=0, **kw).image
    ista = solvers.solve("l1_wavelet", k, momentum="none", **kw).image
    assert off(flat(one), flat(ista)) < 1e-6


def test_a_seed_is_required(case):
    k, given, *_ = case
    with pytest.raises(ValueError, match="seed"):
        solvers.solve("os_l1_wavelet", k, lam=0.02, **given)


def test_m4raw():
    k, maps = m4raw()
    given: dict[str, Any] = {"mask": line_mask(256, 3, 20), "maps": maps, "max_iter": 400}
    wave: dict[str, Any] = {"lam": 0.005, "tol": 1e-4} | given
    low = float(solvers.solve("l1_wavelet", k, **wave).info["objective"][0])
    r = solvers.solve("os_l1_wavelet", k, seed=0, **wave)
    print(f"M4Raw saga: J/J_fista - 1 = {float(r.info['objective'][0]) / low - 1:.1e}")
    assert abs(float(r.info["objective"][0]) / low - 1) < 1e-3
    smooth: dict[str, Any] = wave | {"smoothing": 0.1, "max_iter": 2000, "tol": 1e-5}
    a, b = (solvers.solve(n, k, **smooth) for n in ("lbfgs", "nlcg"))
    js = [float(q.info["objective"][0]) for q in (a, b)]
    print(
        f"M4Raw lbfgs / nlcg: {js[0] / js[1] - 1:.1e}, {[int(q.info['iterations']) for q in (a, b)]}"
    )
    assert abs(js[0] / js[1] - 1) < 1e-4
    kw: dict[str, Any] = wave | {"max_iter": 15, "lam_tv": 0.002, "tol": 1e-3}
    r = solvers.solve("prox_newton_l1_wavelet_tv", k, **kw)
    print(f"M4Raw prox_newton: {r.status()}, {float(r.info['residual'][0]):.1e}")
    assert r.status() == ["converged"]
