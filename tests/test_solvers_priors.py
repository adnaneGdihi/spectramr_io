"""``constrained_sense``, ``iht``, ``nlcg`` and the options of the L1 rows (elastic net, ISTA,
Landweber, cycle spinning) against float64 references over explicit matrices. CUDA against the host
is in ``test_solvers_priors_cuda.py``."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _prior_problems import details, fista, flat, haar, off, problem, system
from _solver_problems import rel
from spectramr_io import solvers

HAAR = {"wavelet": "haar", "levels": 2}
LONG = {"tol": 0.0, "max_iter": 3000}


@pytest.fixture(scope="module")
def case():
    k, mask, maps, truth = problem()
    a, y = system(k, mask, maps)
    return k, {"mask": mask, "maps": maps}, a, y, truth


def soft(v, t):
    return v * np.maximum(1 - t / np.maximum(np.abs(v), 1e-300), 0)


SETS = {
    "real": lambda v, p: v.real + 0j,
    "nonneg": lambda v, p: np.maximum(v.real, 0) + 0j,
    "phase": lambda v, p: (v * p.conj()).real * p,
    "complex": lambda v, p: v,
}


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("values", SETS)
def test_a_constraint_reaches_the_constrained_minimum(case, values, bounded):
    k, kw, a, y, truth = case
    phase = torch.polar(torch.full_like(truth, 3.0), 0.8 * truth).to(torch.complex64)
    p = flat(phase / phase.abs())
    support = (truth > 0).float()
    more, arrays = {"values": values}, {}
    if values == "phase":
        arrays["phase"] = phase
    if bounded or values == "complex":
        arrays["support"], more["upper"] = support, 1.2
    keep = support.numpy().ravel() if "support" in arrays else 1.0
    top = more.get("upper", np.inf)

    def project(v, _):
        v = SETS[values](v, p) * keep
        return v * np.minimum(1, top / np.maximum(np.abs(v), 1e-300))

    r = solvers.solve("constrained_sense", k, arrays=arrays, **more, **kw, **LONG)
    want = fista(a, y, project)
    err = off(flat(r.image), want)
    print(f"constrained_sense {values} bounded={bounded}: {err:.1e}")
    assert err < 1e-5
    x = flat(r.image)
    assert np.abs(x - project(x, 0)).max() < 1e-6 * np.abs(x).max()
    value = 0.5 * np.linalg.norm(a @ want - y) ** 2
    assert float(r.info["objective"][0]) == pytest.approx(value, rel=1e-4)


def test_a_true_constraint_helps_and_its_refusals(case):
    k, mask, maps, truth = problem(noise=0.1, keep=0.25)
    kw = {"mask": mask, "maps": maps, "max_iter": 500, "tol": 1e-5}
    plain = solvers.solve("cg_sense", k, mu=1e-3, **kw)
    r = solvers.solve(
        "constrained_sense", k, values="nonneg", arrays={"support": (truth > 0).float()}, **kw
    )
    print(f"noisy, 25 %: constrained {rel(r.image, truth):.3f}, cg {rel(plain.image, truth):.3f}")
    assert rel(r.image, truth) < 0.8 * rel(plain.image, truth)
    with pytest.raises(ValueError, match="go together"):
        solvers.solve("constrained_sense", k, values="phase", **kw)
    with pytest.raises(ValueError, match="constrains"):
        solvers.solve("constrained_sense", k, values="complex", **kw)
    with pytest.raises(ValueError, match="support"):
        solvers.solve("constrained_sense", k, arrays={"support": torch.ones(4, 4)}, **kw)


def test_iht_takes_the_float64_steps_and_ends_at_a_fixed_point(case):
    k, kw, a, y, _ = case
    psi, d = haar(16, 2), details(16, 2)
    gram, b = a.conj().T @ a, a.conj().T @ y
    lam = 0.05 * np.abs(b).max()

    def step(x, size):
        c = psi @ (x - size * (gram @ x - b))
        return psi.T @ np.where((np.abs(c) > size * lam) | (d == 0), c, 0)

    few = solvers.solve("iht", k, lam=0.05, tol=0.0, max_iter=7, **HAAR, **kw)
    size = 1 / float(few.info["lipschitz"][0])
    x = b
    for _ in range(7):
        x = step(x, size)
    assert off(flat(few.image), x) < 1e-5
    r = solvers.solve("iht", k, lam=0.05, tol=1e-5, max_iter=5000, **HAAR, **kw)
    assert r.status() == ["converged"]
    x = flat(r.image)
    assert off(step(x, size), x) < 2e-5
    count = (np.abs(psi @ x)[d > 0] > 0.5 * size * lam).sum()
    value = 0.5 * np.linalg.norm(a @ x - y) ** 2 + size * lam**2 / 2 * count
    assert float(r.info["objective"][0]) == pytest.approx(value, rel=1e-4)


def test_nlcg_reaches_the_smoothed_minimum(case):
    k, kw, a, y, _ = case
    psi, d = haar(16, 2), details(16, 2)
    gram, b = a.conj().T @ a, a.conj().T @ y
    lam = 0.02 * np.abs(b).max()
    r = solvers.solve("nlcg", k, lam=0.02, smoothing=1e-2, tol=1e-5, max_iter=1000, **HAAR, **kw)
    assert r.status() == ["converged"]
    eps = (1e-2 * np.abs(b).max() / float(r.info["lipschitz"][0])) ** 2
    # The reference: iteratively reweighted least squares, whose fixed point is the minimiser.
    x = b
    for _ in range(300):
        w = d / np.sqrt(np.abs(psi @ x) ** 2 + eps)
        x = np.linalg.solve(gram + lam * (psi.T * w) @ psi, b)
    err = off(flat(r.image), x)
    print(f"nlcg: {int(r.info['iterations'][0])} iterations, {err:.1e} from the minimiser")
    assert err < 1e-4
    c = psi @ flat(r.image)
    value = 0.5 * np.linalg.norm(a @ flat(r.image) - y) ** 2
    value += lam * (d * np.sqrt(np.abs(c) ** 2 + eps)).sum()
    assert float(r.info["objective"][0]) == pytest.approx(value, rel=1e-5)


def test_nlcg_nears_l1_wavelet_as_the_smoothing_goes(case):
    k, kw, *_ = case
    l1 = solvers.solve("l1_wavelet", k, lam=0.02, **HAAR, **LONG, **kw)
    gaps = []
    for smoothing in (1e-1, 1e-2, 1e-3):
        r = solvers.solve("nlcg", k, lam=0.02, smoothing=smoothing, **HAAR, **LONG, **kw)
        gaps.append(rel(r.image, l1.image))
    print("nlcg against l1_wavelet at smoothing 1e-1, 1e-2, 1e-3:", gaps)
    assert gaps[2] < gaps[1] < gaps[0] and gaps[2] < 5e-3


@pytest.mark.parametrize("name", ["l1_image", "l1_wavelet"])
def test_mu_makes_an_elastic_net(case, name):
    k, kw, a, y, _ = case
    n = len(a.T)
    psi, d = (haar(16, 2), details(16, 2)) if name == "l1_wavelet" else (np.eye(n), 1.0)
    b = a.conj().T @ y
    more = HAAR if name == "l1_wavelet" else {}
    r = solvers.solve(name, k, lam=0.02, mu=0.1, **more, **LONG, **kw)
    lam, mu = 0.02 * np.abs(b).max(), 0.1 * float(r.info["lipschitz"][0])
    want = fista(a, y, lambda v, t: psi.T @ soft(psi @ v, t * lam * d) / (1 + t * mu))
    assert off(flat(r.image), want) < 1e-5
    value = 0.5 * np.linalg.norm(a @ want - y) ** 2 + mu / 2 * np.linalg.norm(want) ** 2
    value += lam * np.abs(d * (psi @ want)).sum()
    assert float(r.info["objective"][0]) == pytest.approx(value, rel=1e-5)


@pytest.mark.parametrize("lam", [0.0, 0.03])
def test_ista_and_landweber_are_l1_image_without_momentum(case, lam):
    """``momentum="none"`` is ISTA, and with ``lam=0`` Landweber's iteration, step for step."""
    k, kw, a, y, _ = case
    gram, b = a.conj().T @ a, a.conj().T @ y
    r = solvers.solve("l1_image", k, lam=lam, momentum="none", tol=0.0, max_iter=25, **kw)
    size = 1 / float(r.info["lipschitz"][0])
    x = b
    for _ in range(25):
        x = soft(x - size * (gram @ x - b), size * lam * np.abs(b).max())
    assert off(flat(r.image), x) < 1e-5


def test_cycle_spinning_averages_the_pixel_grid_away():
    """The Haar penalty prefers edges on its own grid; random shifts prefer none."""
    k, mask, maps, truth = problem(h=64, w=64, noise=0.05, keep=0.3)
    kw = {"mask": mask, "maps": maps, "lam": 0.02, "tol": 0.0, "max_iter": 150, **HAAR}
    fixed = solvers.solve("l1_wavelet", k, **kw).image
    one = solvers.solve("l1_wavelet", k, shift="random", seed=5, **kw).image
    same = solvers.solve("l1_wavelet", k.repeat(2, 1, 1, 1), shift="random", seed=5, **kw).image
    print(f"cycle spinning {rel(one, truth):.4f}, fixed grid {rel(fixed, truth):.4f}")
    assert torch.equal(same[1], one[0])
    assert rel(one, truth) < 0.97 * rel(fixed, truth)
    with pytest.raises(ValueError, match="requires seed"):
        solvers.solve("l1_wavelet", k, shift="random", **kw)


@pytest.mark.parametrize("name", ["constrained_sense", "iht", "nlcg"])
def test_items_scales_and_threads(name):
    k, mask, maps, _ = problem(items=2)
    kw = {"mask": mask, "maps": maps, "max_iter": 30, "tol": 0.0}
    kw |= {} if name == "constrained_sense" else {"lam": 0.02}
    batch = torch.stack([k[0], 1e6 * k[1], 1e-6 * k[1], 0 * k[0]])
    r = solvers.solve(name, batch, threads=4, **kw)
    assert r.status()[3] == "no_signal" and not r.image[3].any()
    for i in range(3):
        one = solvers.solve(name, batch[i : i + 1], threads=1, **kw)
        assert torch.equal(one.image[0], r.image[i])
    assert rel(r.image[1] / 1e12, r.image[2]) < 1e-5
