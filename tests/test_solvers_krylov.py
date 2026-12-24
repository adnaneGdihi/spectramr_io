"""The linear rows of the Krylov lane against float64 references over explicit matrices: SciPy's
LSMR, MINRES, GMRES and BiCGSTAB step by step, and NumPy's Chebyshev and block Kaczmarz iterations
written from the papers. CUDA against the host is in ``test_solvers_krylov_cuda.py``."""

from itertools import pairwise
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
linalg = pytest.importorskip("scipy.sparse.linalg")
from _prior_problems import flat, off, problem, system
from _solver_problems import columns, line_mask, m4raw, rel, rss, synthetic
from spectramr_io import solvers
from test_solvers_kspace import centre_columns, error, spirit_kernels
from test_solvers_noncart import ndft
from test_solvers_spirit_pocs import predicted

EXACT: dict[str, Any] = {"lambda_scale": "absolute", "tol": 0.0}
SQUARE = ["cg_sense", "lsmr_sense", "minres_sense", "chebyshev_sense", "kaczmarz_sense"]


@pytest.fixture(scope="module")
def case():
    k, mask, maps, _ = problem()
    return k, {"mask": mask, "maps": maps}, *system(k, mask, maps)


def solved(name, case, steps, mu, **kw: Any):
    k, given, *_ = case
    return solvers.solve(name, k, mu=mu, max_iter=steps, **EXACT, **given, **kw)


def direct(a, y, mu, ref=0):
    return np.linalg.solve(a.conj().T @ a + mu * np.eye(a.shape[1]), a.conj().T @ y + mu * ref)


@pytest.mark.parametrize("steps", [1, 4, 9])
def test_lsmr_takes_scipys_steps(case, steps):
    *_, a, y = case
    mu = 0.02
    want = linalg.lsmr(a, y, damp=mu**0.5, atol=0, btol=0, conlim=0, maxiter=steps)[0]
    x = flat(solved("lsmr_sense", case, steps, mu).image)
    other = flat(solved("lsqr_sense", case, steps, mu).image)
    print(f"lsmr {steps}: {off(x, want):.1e}; lsqr {off(other, want):.1e}")
    assert off(x, want) < 2e-6
    assert steps == 1 or off(other, want) > 1e-4


@pytest.mark.parametrize("steps", [1, 4, 9])
def test_minres_takes_scipys_steps(case, steps):
    """SciPy's MINRES is for real matrices: the complex system as a real one of twice the size has
    the same Lanczos coefficients."""
    *_, a, y = case
    mu = 0.02
    n, b = a.conj().T @ a + mu * np.eye(a.shape[1]), a.conj().T @ y
    real = np.block([[n.real, -n.imag], [n.imag, n.real]])
    x = linalg.minres(real, np.concatenate([b.real, b.imag]), rtol=1e-30, maxiter=steps)[0]
    want = x[: len(b)] + 1j * x[len(b) :]
    got = flat(solved("minres_sense", case, steps, mu).image)
    cg = flat(solved("cg_sense", case, steps, mu, x_init=torch.zeros(1, 16, 16) + 0j).image)
    print(f"minres {steps}: {off(got, want):.1e}; cg {off(cg, want):.1e}")
    assert off(got, want) < 5e-6 and off(cg, want) > 1e-4


def chebyshev(n, b, low, high, steps):
    """Saad, Iterative Methods for Sparse Linear Systems, algorithm 12.1, from 0."""
    theta, delta = (high + low) / 2, (high - low) / 2
    sigma, x, r = theta / delta, np.zeros_like(b), b
    rho, d = 1 / sigma, r / theta
    for _ in range(steps):
        x = x + d
        r = r - n @ d
        new = 1 / (2 * sigma - rho)
        d = new * rho * d + 2 * new / delta * r
        rho = new
    return x


@pytest.mark.parametrize("steps", [1, 5, 30])
@pytest.mark.parametrize("bound", ["operator", "power"])
def test_chebyshev_is_its_recurrence(case, steps, bound):
    *_, a, y = case
    mu, n = 0.05, a.conj().T @ a
    b, top = a.conj().T @ y, np.linalg.eigvalsh(n)[-1]
    r = solved("chebyshev_sense", case, steps, mu, bound=bound)
    # The interval's upper end is recovered from the first step, x_1 = b / (L / 2 + mu).
    first = flat(solved("chebyshev_sense", case, 1, mu, bound=bound).image)
    high = 2 * (np.vdot(first, b) / np.vdot(first, first)).real - 2 * mu
    assert top * (1 - 1e-6) <= high <= 1.5 * top
    system = n + mu * np.eye(len(b))
    want = chebyshev(system, b, mu, high + mu, steps)
    print(f"chebyshev {bound} {steps}: {off(flat(r.image), want):.1e}, L {high / top:.3f} of it")
    assert off(flat(r.image), want) < 5e-6
    if steps == 30:  # an interval that misses the largest eigenvalues diverges
        wrong = chebyshev(system, b, mu, 0.5 * top + mu, steps)
        assert off(wrong, direct(a, y, mu)) > 10


def kaczmarz(blocks, y, mu, relaxation, sweeps, ref):
    x, v = ref.copy(), [np.zeros_like(part) for part in y]
    for _ in range(sweeps):
        for b, (a, top) in enumerate(blocks):
            d = y[b] - a @ x - mu**0.5 * v[b]
            step = relaxation / (top + mu)
            x = x + step * a.conj().T @ d
            v[b] = v[b] + step * mu**0.5 * d
    return x


@pytest.mark.parametrize("blocks,relaxation", [(None, 1.0), (2, 1.5), (3, 0.7)])
def test_kaczmarz_is_its_sweeps(case, blocks, relaxation):
    _, given, a, y = case
    mu, rows = 0.02, 16 * 16
    g = torch.Generator().manual_seed(4)
    ref = 0.1 * torch.randn(1, 16, 16, dtype=torch.complex64, generator=g)
    count = blocks or 4
    cut = [b * 4 // count for b in range(count + 1)]
    parts, data = [], []
    for lo, hi in pairwise(cut):
        top = float(given["maps"][0, lo:hi].abs().square().sum(0).max())
        parts.append((a[lo * rows : hi * rows], top))
        data.append(y[lo * rows : hi * rows])
    kw: dict[str, Any] = {"blocks": blocks, "relaxation": relaxation, "x_ref": ref}
    x = flat(solved("kaczmarz_sense", case, 6, mu, **kw).image)
    want = kaczmarz(parts, data, mu, relaxation, 6, flat(ref))
    turned = kaczmarz(parts[::-1], data[::-1], mu, relaxation, 6, flat(ref))
    print(f"kaczmarz {blocks} {relaxation}: {off(x, want):.1e}; reversed {off(turned, want):.1e}")
    assert off(x, want) < 2e-6 and off(turned, want) > 1e-5
    end = flat(solved("kaczmarz_sense", case, 4000, mu, **kw).image)
    assert off(end, direct(a, y, mu, flat(ref))) < 2e-5


def test_kaczmarz_refusals(case):
    for kw, match in [({"relaxation": 2.0}, "below 2"), ({"blocks": 5}, "5 blocks of 4 coils")]:
        with pytest.raises(ValueError, match=match):
            solved("kaczmarz_sense", case, 5, 0.1, **kw)


@pytest.mark.parametrize("name", SQUARE)
def test_the_rows_of_one_problem_solve_it(case, name):
    k, given, a, y = case
    kw: dict[str, Any] = {"mu": 0.05, "lambda_scale": "absolute", "max_iter": 4000, "tol": 1e-6}
    r = solvers.solve(name, k, **kw, **given)
    err = off(flat(r.image), direct(a, y, 0.05))
    print(f"{name}: {err:.1e}, {r.status()} after {int(r.info['iterations'])}")
    assert err < 2e-5 and r.status() == ["converged"]


def test_m4raw_agrees_with_cg():
    k, maps = m4raw()
    kw: dict[str, Any] = {"mask": line_mask(256, 3, 20), "maps": maps, "mu": 0.02}
    want = solvers.solve("cg_sense", k, max_iter=500, tol=1e-6, **kw).image
    for name in SQUARE[1:]:
        r = solvers.solve(name, k, max_iter=2000, tol=2e-6, **kw)
        its = int(r.info["iterations"])
        print(f"M4Raw {name}: {rel(r.image, want):.1e} from cg_sense after {its}, {r.status()}")
        assert rel(r.image, want) < 2e-4


def scattered(field_hz):
    """``(data, maps, arrays, A, A_0)``: 700 random points over 10 ms of a 16 x 16 image under a
    smooth field; ``A`` with it, ``A_0`` without."""
    k, maps = synthetic(items=1, coils=4, h=16, w=16)
    g = torch.Generator().manual_seed(3)
    traj = (torch.rand(2, 700, generator=g) * 2 - 1) * torch.pi
    t = torch.linspace(0, 0.01, 700)
    y, x = torch.meshgrid(torch.linspace(-1, 1, 16), torch.linspace(-1, 1, 16), indexing="ij")
    field = field_hz * torch.sin(y + 2 * x)
    e = ndft(traj.double().numpy(), (16, 16))
    plain = np.concatenate([e * s.ravel()[None] for s in maps[0].numpy().astype(np.complex128)])
    turn = np.exp(2j * np.pi * np.outer(t.double().numpy(), field.double().numpy().ravel()))
    a = plain * np.tile(turn, (4, 1))
    truth = rss(k)[0] * torch.polar(torch.ones(16, 16), y)
    data = a @ flat(truth)
    noise = np.random.default_rng(0).standard_normal((2, data.size))
    data = data + 0.05 * np.abs(data).max() * (noise[0] + 1j * noise[1])
    data = torch.from_numpy(data.reshape(1, 4, 700).astype(np.complex64))
    arrays = {"trajectory": traj, "field_map": field, "sample_times": t}
    return data, maps[:1], arrays, a, plain


@pytest.mark.parametrize("name", ["gmres_sense_b0", "bicgstab_sense_b0"])
def test_off_resonance_with_the_plain_adjoint(name):
    data, maps, arrays, a, plain = scattered(20.0)
    y = flat(data)
    top = np.linalg.norm(a, 2) ** 2
    mu = 0.02 * top
    n, b = plain.conj().T @ a + mu * np.eye(256), plain.conj().T @ y
    want = np.linalg.solve(n, b)
    kw: dict[str, Any] = {
        "maps": maps,
        "arrays": arrays,
        "segments": 16,
        "mu": mu,
        "lambda_scale": "absolute",
    }
    r = solvers.solve(name, data, max_iter=200, tol=1e-6, **kw)
    matched = np.linalg.solve(a.conj().T @ a + mu * np.eye(256), a.conj().T @ y)
    x = flat(r.image)
    print(f"{name}: {off(x, want):.1e}; the matched system {off(matched, want):.2f} away")
    assert off(x, want) < 5e-5 and off(matched, want) > 0.01 and r.status() == ["converged"]
    # SciPy's steps on the dense system.
    if name.startswith("gmres"):
        steps: dict[str, Any] = {"restart": 4, "max_iter": 3}
        ref = linalg.gmres(n, b, x0=0 * b, restart=4, maxiter=3, rtol=0, atol=0)[0]
    else:
        steps = {"max_iter": 4}
        ref = linalg.bicgstab(n, b, x0=0 * b, maxiter=4, rtol=0, atol=0)[0]
    zero = torch.zeros_like(r.image)
    got = solvers.solve(name, data, x_init=zero, tol=0.0, **steps, **kw)
    print(f"{name}: SciPy's iterate {off(flat(got.image), ref):.1e}")
    assert off(flat(got.image), ref) < 1e-4
    assert off(x, ref) > 1e-3


def test_without_a_field_the_square_system_is_cg_sense_nuffts():
    data, maps, arrays, *_ = scattered(0.0)
    kw: dict[str, Any] = {"maps": maps, "mu": 0.02, "tol": 1e-6}
    plain: dict[str, Any] = {"trajectory": arrays["trajectory"]}
    want = solvers.solve("cg_sense_nufft", data, arrays=plain, max_iter=300, **kw).image
    for name in ("gmres_sense_b0", "bicgstab_sense_b0"):
        r = solvers.solve(name, data, arrays=arrays, segments=8, max_iter=200, **kw)
        # Both weights are relative to an estimate of the same ||A||^2.
        assert rel(r.image, want) < 1e-3, name


@pytest.mark.parametrize("name", ["gmres_spirit", "bicgstab_spirit"])
def test_spirit_as_a_square_system(name):
    k, _ = synthetic(items=1, coils=4, h=32, w=24)
    g = torch.Generator().manual_seed(2)
    k = k + 0.01 * k.abs().max() * torch.randn(k.shape, dtype=k.dtype, generator=g)
    mask = columns(24, 2, 12, 32)
    y = (k * mask)[0].numpy().astype(np.complex128)
    weights = spirit_kernels(k[0].numpy(), centre_columns(mask))
    free = 1 - mask.double().numpy()
    shape, size = y.shape, y.size

    def apply(x):
        return (-free * predicted(free * x.reshape(shape), weights)).ravel()

    n = linalg.LinearOperator((size, size), matvec=apply, dtype=np.complex128)
    b = (free * predicted(y, weights)).ravel()
    if name.startswith("gmres"):
        kw: dict[str, Any] = {"restart": 5, "max_iter": 2}
        ref = linalg.gmres(n, b, restart=5, maxiter=2, rtol=0, atol=0)[0]
    else:
        kw: dict[str, Any] = {"max_iter": 5}
        ref = linalg.bicgstab(n, b, maxiter=5, rtol=0, atol=0)[0]
    got = solvers.solve(name, k * mask, mask=mask, tol=0.0, **kw).outputs["kspace"][0].numpy()
    err = off((got * free).ravel(), ref)
    print(f"{name}: SciPy's iterate {err:.1e}")
    assert err < 5e-4
    assert np.abs(got * (1 - free) - y).max() < 1e-6 * np.abs(y).max()
    r = solvers.solve(name, k * mask, mask=mask, max_iter=100, tol=1e-5)
    x = r.outputs["kspace"][0].numpy()
    left = np.linalg.norm(free * predicted(x, weights)) / np.linalg.norm(b)
    pocs = solvers.solve("spirit_pocs", k * mask, mask=mask, max_iter=3000, tol=1e-6)
    print(f"{name}: {r.status()}, residual outside {left:.1e}, pocs {pocs.status()}")
    assert r.status() == ["converged"] and left < 2e-3
    if pocs.status() == ["converged"]:
        assert rel(r.outputs["kspace"], pocs.outputs["kspace"]) < 5e-3


def test_m4raw_spirit():
    k, _ = m4raw()
    mask = columns(256, 2, 24, 256)
    y, truth = k * mask, rss(k)
    errors = {"zero": error(rss(y), truth)}
    for name in ("spirit", "gmres_spirit", "bicgstab_spirit"):
        r = solvers.solve(name, y, mask=mask)
        errors[name] = error(rss(r.outputs["kspace"]), truth)
        print(name, r.status(), f"{float(r.info['residual'][0]):.1e}")
    print(f"M4Raw: {errors}")
    assert max(errors["gmres_spirit"], errors["bicgstab_spirit"]) < errors["zero"]
