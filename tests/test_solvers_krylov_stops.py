"""What the Krylov lane's rows report when they stop, against float64: the optimality residual of the
relaxed and split ADMM, the stop of ``spdhg_tv_sense`` under scaled coil maps, and a diverging
``vdamp``."""

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _krylov_problems import D, clip, peak_of
from _prior_problems import flat, off, problem, system
from spectramr_io import solvers
from test_solvers_krylov_tv import admm_minimum


@pytest.fixture(scope="module")
def case():
    k, mask, maps, _ = problem()
    return k, {"mask": mask, "maps": maps}, *system(k, mask, maps)


def certificate(a, y, lam, rho, alpha, r, steps, top):
    """The residual of ADMM's optimality conditions at its last iterate, relative to ``||A^H y||``:
    ``K x = z``, and the gradient ``A^H u_0 + D^T u_1`` of the duals ``u`` it holds."""
    b = a.conj().T @ y
    inverse = np.linalg.inv((r or 1) * a.conj().T @ a + rho * D.T @ D)
    z, w = np.zeros(2 * a.shape[1], complex), np.zeros(2 * a.shape[1], complex)
    z0 = w0 = np.zeros_like(y)
    for _ in range(steps):
        x = inverse @ ((r * a.conj().T @ (z0 - w0) if r else b) + rho * D.T @ (z - w))
        q = alpha * D @ x + (1 - alpha) * z + w
        w = clip(q, lam / rho)
        z = q - w
        if r:
            q0 = alpha * a @ x + (1 - alpha) * z0 + w0
            z0 = (y + r * q0) / (1 + r)
            w0 = q0 - z0
    # With the data split, A^H u_0 stands for the data gradient at z_0.
    gradient = a.conj().T @ (r * w0 if r else a @ x - y) + rho * D.T @ w
    primal = np.linalg.norm(D @ x - z) ** 2
    primal += top * np.linalg.norm(a @ x - z0) ** 2 if r else 0
    return np.sqrt(primal + np.linalg.norm(gradient) ** 2) / np.linalg.norm(b)


@pytest.mark.parametrize("alpha", [1.0, 1.7, 0.3])
@pytest.mark.parametrize("r", [None, 0.6])
def test_admm_reports_the_residual_of_its_optimality_conditions(case, alpha, r):
    k, given, a, y = case
    given = given | {"maps": 3 * given["maps"]}
    a, k = 3 * a, 3 * k
    y = 3 * y
    kw: dict[str, Any] = {"lam": 0.02, "rho": 0.2, "cg_iter": 80, "tol": 0.0, "max_iter": 6}
    got = solvers.solve("tv_sense_admm", k, relaxation=alpha, data_rho=r, **kw, **given)
    top = float(got.info["lipschitz"][0])
    want = certificate(a, y, 0.02 * peak_of(a, y), 0.2 * top, alpha, r, 6, top)
    print(f"admm {alpha} {r}: reported {float(got.info['residual'][0]):.5e}, is {want:.5e}")
    assert float(got.info["residual"][0]) == pytest.approx(want, rel=1e-3)


@pytest.mark.parametrize("scale", [1.0, 30.0])
def test_converged_means_the_same_for_any_scale_of_the_maps(case, scale):
    k, given, a, y = case
    low = admm_minimum(a, y, 0.02 * peak_of(a, y), 4000)
    maps = scale * given["maps"]
    kw: dict[str, Any] = {"lam": 0.02, "seed": 1, "tol": 1e-3, "max_iter": 20000}
    r = solvers.solve("spdhg_tv_sense", scale * k, mask=given["mask"], maps=maps, **kw)
    print(f"spdhg maps * {scale}: {off(flat(r.image), low):.1e}, {int(r.info['iterations'][0])}")
    assert r.status() == ["converged"] and off(flat(r.image), low) < 1e-2


def diverging():
    """``(image, kspace, options)`` of a small plane on which VDAMP leaves its solution."""
    h, w = 16, 32
    y, x = np.mgrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j]
    p = np.where(np.hypot(x, y) < 0.25, 1, np.clip(1.1 - np.hypot(x, y), 0.2, 1))
    image = (x**2 + 2 * y**2 < 0.5) * np.exp(1j * x) + 0.5 * ((x - 0.3) ** 2 + y**2 < 0.05)
    # The third mask of the generator: the first two end near the solution.
    g = np.random.default_rng(5)
    for _ in range(2):
        g.random((h, w)), g.standard_normal(2 * h * w)
    mask = (g.random((h, w)) < p).astype(np.float32)
    shifted = np.fft.fftn(np.fft.ifftshift(image), norm="ortho")
    k = (np.fft.fftshift(shifted) * mask).astype(np.complex64)
    kw: dict[str, Any] = {
        "mask": torch.from_numpy(mask),
        "arrays": {"probability": torch.from_numpy(p.astype(np.float32))},
        "wavelet": "haar",
        "levels": 2,
    }
    return image, torch.from_numpy(k)[None, None], kw


def test_vdamp_ends_as_diverged_and_gives_back_its_steadiest_estimate():
    image, k, kw = diverging()
    calm = torch.zeros_like(k)
    r = solvers.solve("vdamp", torch.cat([k, calm]), max_iter=60, **kw)
    path = [solvers.solve("vdamp", k, max_iter=n, **kw) for n in range(1, 12)]
    change = [float(q.info["residual"][0]) for q in path]
    errors = [np.linalg.norm(q.image[0].numpy() - image) / np.linalg.norm(image) for q in path]
    got = np.linalg.norm(r.image[0].numpy() - image) / np.linalg.norm(image)
    print(f"vdamp: {r.status()}, error {got:.3f}; on the way {[f'{e:.3f}' for e in errors]}")
    best = int(np.argmin(change))
    assert r.status()[0] == "diverged" and int(r.info["iterations"][0]) < 60
    assert float(r.info["residual"][0]) == pytest.approx(change[best], rel=1e-5)
    assert off(flat(r.image[:1]), flat(path[best].image)) < 1e-5 and got < 0.2


def test_vdamp_of_a_full_mask_without_noise_is_the_image():
    image, _, kw = diverging()
    full = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(image), norm="ortho"))
    ones = torch.ones(16, 32)
    kw = kw | {"mask": ones, "arrays": {"probability": ones}}
    k = torch.from_numpy(full.astype(np.complex64))[None, None]
    assert off(flat(solvers.solve("vdamp", k, **kw).image), image.ravel()) < 1e-6
