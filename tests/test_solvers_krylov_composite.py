"""The composite rows of the Krylov lane (``lbfgs``, ``prox_newton_l1_wavelet_tv``,
``spdhg_tv_sense``, ``os_l1_wavelet``) and the Douglas-Rachford and SDMM options of
``tv_sense_admm`` against float64 references over explicit matrices, written from the papers."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
optimize = pytest.importorskip("scipy.optimize")
from _prior_problems import details, fista, flat, haar, off, problem, system
from _solver_problems import line_mask, m4raw
from spectramr_io import solvers

N = 16
HAAR = {"wavelet": "haar", "levels": 2}
PSI, DETAIL = haar(N, 2), details(N, 2)


@pytest.fixture(scope="module")
def case():
    k, mask, maps, _ = problem()
    a, y = system(k, mask, maps)
    return k, {"mask": mask, "maps": maps}, a, y


def differences():
    """The periodic forward differences, rows then columns, of a flattened ``(N, N)`` image."""
    step = np.roll(np.eye(N), 1, 1) - np.eye(N)
    return np.concatenate([np.kron(step, np.eye(N)), np.kron(np.eye(N), step)])


D = differences()


def length(u):
    return np.sqrt((np.abs(u.reshape(2, -1)) ** 2).sum(0))


def clip(u, lam):
    return (u.reshape(2, -1) / np.maximum(length(u) / lam, 1)).ravel()


def soft(v, t):
    return v * np.maximum(1 - t / np.maximum(np.abs(v), 1e-300), 0)


def l1(v, t):
    """The prox of ``t ||D Psi .||_1``."""
    c = PSI @ v
    return PSI.T @ np.where(DETAIL > 0, soft(c, t), c)


def tv_value(x, a, y, lam):
    return 0.5 * np.linalg.norm(a @ x - y) ** 2 + lam * length(D @ x).sum()


def peak_of(a, y):
    return np.abs(a.conj().T @ y).max()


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
    kw = {"lam": 0.02, "smoothing": 0.01, "tol": 0.0, "memory": memory} | HAAR | given
    r = solvers.solve("lbfgs", k, max_iter=steps, **kw)
    peak = peak_of(a, y)
    eps = (0.01 * peak / float(r.info["lipschitz"][0])) ** 2
    want = lbfgs(a, y, 0.02 * peak, eps, memory, steps)
    wrong = lbfgs(a, y, 0.02 * peak, eps, memory + 1, steps)
    x = flat(r.image)
    print(f"lbfgs memory={memory}: {off(x, want):.1e}; one pair more {off(wrong, want):.1e}")
    assert off(x, want) < 1e-5 and (memory == 10 or off(wrong, want) > 1e-4)


def test_lbfgs_is_at_scipys_minimum_and_quicker_than_nlcg(case):
    k, given, a, y = case
    kw = {"lam": 0.02, "smoothing": 1e-3, "max_iter": 2000, "tol": 1e-5} | HAAR | given
    kw["check_every"] = 1
    r = solvers.solve("lbfgs", k, **kw)
    peak = peak_of(a, y)
    eps = (1e-3 * peak / float(r.info["lipschitz"][0])) ** 2
    value, gradient = smoothed(a, y, 0.02 * peak, eps)
    n = N * N

    def split(v):
        g = gradient(v[:n] + 1j * v[n:])
        return value(v[:n] + 1j * v[n:]), np.concatenate([g.real, g.imag])

    options = {"maxiter": 20000, "maxfun": 40000, "ftol": 0, "gtol": 1e-9}
    v = optimize.minimize(split, np.zeros(2 * n), jac=True, method="L-BFGS-B", options=options).x
    want = v[:n] + 1j * v[n:]
    other = solvers.solve("nlcg", k, **kw)
    its = [int(q.info["iterations"][0]) for q in (r, other)]
    print(f"lbfgs: {off(flat(r.image), want):.1e} from SciPy, {its} iterations (lbfgs, nlcg)")
    assert off(flat(r.image), want) < 1e-4 and its[0] < its[1]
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
    kw = {"lam": 0.01, "lam_tv": 0.01, "smoothing": 0.01, "inner": 60} | HAAR | given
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
        q = solvers.solve("prox_newton_l1_wavelet_tv", k, max_iter=20, **(kw | {part: 0.0}))
        assert off(flat(q.image), want) > 1e-3, part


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
    kw = {"lam": 0.02, "order": "all", "seed": 0, "sigma": 0.5, "tol": 0.0}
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
    kw = {"lam": 0.02, "blocks": blocks} | given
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
    kw = {"lam": 0.02, "rho": 0.2, "cg_iter": 60, "tol": 0.0, "max_iter": 7}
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
    kw = {"lam": 0.02, "rho": 0.2, "cg_iter": 80, "tol": 0.0} | given
    r = solvers.solve("tv_sense_admm", k, data_rho=data_rho, max_iter=6, **kw)
    top, lam = float(r.info["lipschitz"][0]), 0.02 * peak_of(a, y)
    want = sdmm(a, y, lam, 0.2 * top, data_rho, 6)
    plain = flat(solvers.solve("tv_sense_admm", k, max_iter=6, **kw).image)
    x = flat(r.image)
    print(f"SDMM {data_rho}: {off(x, want):.1e}; plain ADMM {off(plain, want):.1e} away")
    assert off(x, want) < 2e-5
    end = flat(solvers.solve("tv_sense_admm", k, data_rho=data_rho, max_iter=1500, **kw).image)
    assert off(end, tv_minimum) < 1e-4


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
    kw = {"lam": 0.02, "seed": 0} | HAAR | given
    lam = 0.02 * peak_of(a, y)
    tops = given["maps"][0].abs().square().amax((-2, -1)).double().tolist()
    r = solvers.solve("os_l1_wavelet", k, correction="none", max_iter=4, tol=0.0, **kw)
    want = ordered_subsets(a, y, lam, tops, 4)
    low = fista(a, y, lambda v, t: l1(v, t * lam))
    long = {"max_iter": 3000, "tol": 1e-5}
    stalled = solvers.solve("os_l1_wavelet", k, correction="none", **long, **kw)
    saga = solvers.solve("os_l1_wavelet", k, **long, **kw)
    ends = [off(flat(q.image), low) for q in (stalled, saga)]
    print(f"os steps {off(flat(r.image), want):.1e}; ends {ends}, {saga.status()}")
    assert off(flat(r.image), want) < 3e-6
    assert ends[1] < 5e-5 and ends[0] > 10 * ends[1] and saga.status() == ["converged"]


def test_one_subset_is_ista(case):
    k, given, *_ = case
    kw = {"lam": 0.02, "max_iter": 20, "tol": 0.0} | HAAR | given
    one = solvers.solve("os_l1_wavelet", k, blocks=1, correction="none", seed=0, **kw).image
    ista = solvers.solve("l1_wavelet", k, momentum="none", **kw).image
    assert off(flat(one), flat(ista)) < 1e-6


def test_a_seed_is_required(case):
    k, given, *_ = case
    for name in ("spdhg_tv_sense", "os_l1_wavelet"):
        with pytest.raises(ValueError, match="seed"):
            solvers.solve(name, k, lam=0.02, **given)


def test_m4raw():
    k, maps = m4raw()
    given = {"mask": line_mask(256, 3, 20), "maps": maps, "max_iter": 400}
    tv = {"lam": 0.002, "tol": 1e-4} | given
    low = float(solvers.solve("tv_sense_admm", k, **tv).info["objective"][0])
    r = solvers.solve("spdhg_tv_sense", k, seed=0, **tv)
    print(f"M4Raw spdhg: J/J_admm - 1 = {float(r.info['objective'][0]) / low - 1:.1e}")
    assert abs(float(r.info["objective"][0]) / low - 1) < 1e-3
    wave = {"lam": 0.005, "tol": 1e-4} | given
    low = float(solvers.solve("l1_wavelet", k, **wave).info["objective"][0])
    r = solvers.solve("os_l1_wavelet", k, seed=0, **wave)
    print(f"M4Raw saga: J/J_fista - 1 = {float(r.info['objective'][0]) / low - 1:.1e}")
    assert abs(float(r.info["objective"][0]) / low - 1) < 1e-3
    smooth = wave | {"smoothing": 1e-2, "max_iter": 2000, "tol": 2e-5}
    a, b = (solvers.solve(n, k, **smooth) for n in ("lbfgs", "nlcg"))
    js = [float(q.info["objective"][0]) for q in (a, b)]
    print(
        f"M4Raw lbfgs / nlcg: {js[0] / js[1] - 1:.1e}, {[int(q.info['iterations']) for q in (a, b)]}"
    )
    assert abs(js[0] / js[1] - 1) < 1e-4
    kw = wave | {"max_iter": 15, "lam_tv": 0.002, "tol": 1e-3}
    r = solvers.solve("prox_newton_l1_wavelet_tv", k, **kw)
    print(f"M4Raw prox_newton: {r.status()}, {float(r.info['residual'][0]):.1e}")
    assert r.status() == ["converged"]
