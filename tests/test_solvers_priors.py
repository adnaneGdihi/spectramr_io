"""``constrained_sense``, ``iht``, ``nlcg`` and the options of the L1 rows (elastic net, ISTA,
Landweber, cycle spinning) against float64 references over explicit matrices. CUDA against the host
is in ``test_solvers_priors_cuda.py``."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _dynamic_problems import dft2
from _prior_problems import details, fista, flat, haar, iht_steps, off, problem, system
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


def constrained(values, bounded):
    """``(data, kwargs, arrays, options, A, y, project)``: an image with a negative and a bright part
    inside the support, a stray one outside and a part out of phase, times the known phase for ``values="phase"``."""
    k, mask, maps, truth = problem()
    support = (truth > 0).float()
    image = truth * 1.0
    image[5:8, 5:8] = -0.8
    image[0, 0] = 0.5
    image = image + 0.3j * (truth > 1)
    phase = torch.polar(torch.full_like(truth, 3.0), 0.8 * truth).to(torch.complex64)
    p = flat(phase / phase.abs())
    if values == "phase":
        image = image * (phase / phase.abs())
    k = dft2(maps.to(torch.complex128) * image)[0:1] * mask
    options, arrays = {"values": values}, {}
    if values == "phase":
        arrays["phase"] = phase
    if bounded or values == "complex":
        arrays["support"], options["upper"] = support, 1.2
    keep, top = (
        support.numpy().ravel() if "support" in arrays else 1.0,
        options.get("upper", np.inf),
    )

    def project(v, _):
        v = SETS[values](v, p) * keep
        return v * np.minimum(1, top / np.maximum(np.abs(v), 1e-300))

    k = k.to(torch.complex64)
    return k, {"mask": mask, "maps": maps}, arrays, options, *system(k, mask, maps), project


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("values", SETS)
def test_a_constraint_reaches_the_constrained_minimum(values, bounded):
    k, kw, arrays, options, a, y, project = constrained(values, bounded)
    r = solvers.solve("constrained_sense", k, arrays=arrays, **options, **kw, **LONG)
    want = fista(a, y, project)
    err = off(flat(r.image), want)
    # What each part of the set changes: without it the minimiser is another.
    free = np.linalg.lstsq(a, y, rcond=None)[0]
    print(f"constrained_sense {values} bounded={bounded}: {err:.1e}; free {off(free, want):.2f}")
    assert err < 1e-5 and off(free, want) > 0.05
    if "upper" in options:
        assert (np.abs(want) > 1.2 - 1e-6).sum() > 5
        assert np.abs(free[flat(arrays["support"]).real == 0]).max() > 0.3
    if values == "nonneg":
        real = fista(a, y, lambda v, t: v.real + 0j)
        assert real.real.min() < -0.5 and off(real, want) > 0.05
    if values == "phase":
        # Negative multiples of the phase are kept.
        assert (want * constrained_phase(arrays).conj()).real.min() < -0.5
    x = flat(r.image)
    assert np.abs(x - project(x, 0)).max() < 1e-6 * np.abs(x).max()
    value = 0.5 * np.linalg.norm(a @ want - y) ** 2
    assert float(r.info["objective"][0]) == pytest.approx(value, rel=1e-4, abs=1e-6)


def constrained_phase(arrays):
    return flat(arrays["phase"] / arrays["phase"].abs())


@pytest.mark.parametrize("value", [0.5, 2.0, -1.0])
def test_a_support_is_0_or_1(case, value):
    """0.5 scaled the image in every step and 2 made the steps grow without bound."""
    k, kw, *_, truth = case
    support = (truth > 0).float()
    solvers.solve("constrained_sense", k, arrays={"support": support}, **kw)
    support[8, 8] = value
    with pytest.raises(ValueError, match="support must be 0 or 1.*item 0"):
        solvers.solve("constrained_sense", k, arrays={"support": support}, **kw)
    two = torch.stack([(truth > 0).float(), support])
    with pytest.raises(ValueError, match="item 1"):
        solvers.solve("constrained_sense", k.repeat(2, 1, 1, 1), arrays={"support": two}, **kw)


def test_a_phase_of_0_is_the_phase_0(case):
    k, kw, *_, truth = case
    zero = {"phase": torch.zeros_like(truth).to(torch.complex64)}
    a = solvers.solve("constrained_sense", k, values="phase", arrays=zero, **kw).image
    assert rel(a, solvers.solve("constrained_sense", k, values="real", **kw).image) < 1e-6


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
    """Its threshold is a jump: the steps agree because no detail comes within 1e-4 of it."""
    k, kw, a, y, _ = case
    psi, d = basis = haar(16, 2), details(16, 2)
    lam = 0.05 * np.abs(a.conj().T @ y).max()
    few = solvers.solve("iht", k, lam=0.05, tol=0.0, max_iter=7, **HAAR, **kw)
    size = 1 / float(few.info["lipschitz"][0])
    want, margin = iht_steps(a, y, lam, size, basis, 7)
    err = off(flat(few.image), want)
    r = solvers.solve("iht", k, lam=0.05, tol=1e-5, max_iter=5000, **HAAR, **kw)
    x = flat(r.image)
    gram, b = a.conj().T @ a, a.conj().T @ y
    c = psi @ (x - size * (gram @ x - b))
    moved = off(psi.T @ np.where((np.abs(c) > size * lam) | (d == 0), c, 0), x)
    last = np.abs(np.abs(c[d > 0]) / (size * lam) - 1).min()
    print(
        f"iht: 7 steps {err:.1e}, margin {margin:.1e}; fixed point {moved:.1e}, margin {last:.1e}"
    )
    assert margin > 1e-4 and err < 1e-5
    assert r.status() == ["converged"]
    assert last > 1e-4 and moved < 2e-5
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


def test_random_shifts_reduce_the_error_of_a_haar_penalty():
    """Edges on Haar's own grid cost less than others; a new grid in every step evens that out."""
    k, mask, maps, truth = problem(h=64, w=64, noise=0.05, keep=0.3)
    kw = {"mask": mask, "maps": maps, "lam": 0.02, "max_iter": 150, **HAAR}
    fixed = rel(solvers.solve("l1_wavelet", k, tol=0.0, **kw).image, truth)
    err = {}
    for momentum in ("auto", "nesterov"):
        more = {"shift": "random", "momentum": momentum}
        runs = [solvers.solve("l1_wavelet", k, seed=q, **more, **kw) for q in range(4)]
        err[momentum] = [rel(r.image, truth) for r in runs]
    print(f"fixed grid {fixed:.4f}, random shifts {err}")
    assert max(err["auto"]) < 0.8 * fixed
    assert all(a < b for a, b in zip(err["auto"], err["nesterov"], strict=True))


def test_random_shifts_claim_no_convergence(case):
    """The iterate goes on moving, so a tolerance it happens to meet means nothing."""
    k, kw, *_ = case
    kw = kw | {"lam": 0.02, "max_iter": 40, "tol": 0.5, **HAAR}
    assert solvers.solve("l1_wavelet", k, **kw).status() == ["converged"]
    r = solvers.solve("l1_wavelet", k, shift="random", seed=5, **kw)
    assert r.status() == ["max_iter"] and int(r.info["iterations"][0]) == 40
    plain = solvers.solve("l1_wavelet", k, shift="random", seed=5, momentum="none", **kw)
    assert torch.equal(r.image, plain.image)
    two = solvers.solve("l1_wavelet", k.repeat(2, 1, 1, 1), shift="random", seed=5, **kw)
    assert torch.equal(two.image[1], r.image[0])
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
