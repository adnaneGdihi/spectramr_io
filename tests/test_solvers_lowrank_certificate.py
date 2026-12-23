"""Every lowrank method's reported residual and status against values computed outside the solver
in float64, at a converging and at a hostile setting; and the rules every method obeys (an empty
mask is refused, the result does not depend on the data's scale).

The proximal methods report the gradient mapping at the point of the last prox; the step is
nonexpansive, so the mapping at ``x`` computed here is no larger. ``subspace_cg`` reports the
normal-equation residual itself."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _lowrank_problems import block_svt, svt, temporal_soft
from _solver_problems import line_mask, rel, synthetic
from spectramr_io import solvers

E, H, W, K = 4, 32, 24, 2
CASES = {
    "nuclear": {"lam": 0.05},
    "llr": {"lam": 0.02, "block": 8, "shift": "fixed"},
    "temporal_fft": {"lam": 0.02},
    "l_plus_s": {"lam_low_rank": 0.05, "lam_sparse": 0.02},
    "subspace_cg": {"mu": 0.01},
}
TOL = 1e-3


def problem():
    k, maps = synthetic(items=E, coils=4, h=H, w=W)
    lines = torch.stack([line_mask(W, 2, 6, seed=s).reshape(W) for s in range(E)])
    mask = lines[:, None, :].expand(E, H, W)
    basis = torch.linalg.qr(torch.randn(E, K, dtype=torch.complex64))[0]
    return k * mask[:, None], mask.contiguous(), maps[:1], basis


def fft(x, inverse=False):
    f = torch.fft.ifft2 if inverse else torch.fft.fft2
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    return torch.fft.fftshift(f(x, norm="ortho"), dim=(-2, -1))


def adjoint(k, mask, maps):
    return (maps.conj() * fft(mask[:, None] * k, inverse=True)).sum(1)


def certificate(name, r, k, mask, maps, basis):
    """The residual of the returned iterate, in float64."""
    k, maps = k.to(torch.complex128), maps.to(torch.complex128)
    mask, basis = mask.double(), basis.to(torch.complex128)

    def normal(x):
        return adjoint(mask[:, None] * fft(maps * x[:, None]), mask, maps)

    b = adjoint(k, mask, maps)
    norm = torch.linalg.vector_norm
    lam = float(r.info["lambda_absolute"])
    if name == "subspace_cg":
        c = r.outputs["coefficients"].to(torch.complex128)

        def down(x):
            return torch.einsum("ek,ehw->khw", basis.conj(), x)

        x = torch.einsum("ek,khw->ehw", basis, c)
        return float(norm(down(b - normal(x)) - lam * c) / norm(down(b)))
    step = float(r.info["step"])
    if name == "l_plus_s":
        low, sparse = (r.outputs[n].to(torch.complex128) for n in ("low_rank", "sparse"))
        g = normal(low + sparse) - b
        u = svt((low - step * g).to(torch.complex128), step * lam)[0]
        t = step * float(r.info["lambda_sparse"])
        v = torch.from_numpy(temporal_soft((sparse - step * g).numpy(), t)[0])
        moved = torch.stack([low - u, sparse - v])
        return float(norm(moved) / step / (norm(b) * np.sqrt(2)))
    x = r.image.to(torch.complex128)
    z = x - step * (normal(x) - b)
    if name == "nuclear":
        u = svt(z, step * lam)[0]
    elif name == "llr":
        u = block_svt(z, step * lam, 8)[0]
    else:
        u = torch.from_numpy(temporal_soft(z.numpy(), step * lam)[0])
    return float(norm(x - u) / step / norm(b))


@pytest.mark.parametrize("hostile", [False, True])
@pytest.mark.parametrize("name", CASES)
def test_the_reported_residual_and_status_hold_outside_the_solver(name, hostile):
    k, mask, maps, basis = problem()
    kw = CASES[name] | {"mask": mask, "maps": maps, "tol": TOL, "max_iter": 500, "check_every": 1}
    if name == "subspace_cg":
        kw["arrays"] = {"basis": basis}
    if hostile:
        kw["max_iter"] = 1
        if name in ("nuclear", "llr", "temporal_fft"):
            kw["x_init"] = 1e4 * torch.randn(E, H, W, dtype=torch.complex64)
    r = solvers.solve(name, k, **kw)
    reported = float(r.info["residual"])
    truth = certificate(name, r, k, mask, maps, basis)
    print(f"{name} hostile={hostile}: {r.status()}, reported {reported:.3e}, outside {truth:.3e}")
    if name == "subspace_cg":
        assert abs(reported - truth) <= 1e-3 * truth + 4e-7
    else:
        assert truth <= reported * 1.001 + 1e-6
    if hostile:
        assert r.status() == ["max_iter"] and truth > TOL
    else:
        assert r.status() == ["converged"] and truth <= 1.3 * TOL


@pytest.mark.parametrize("name", CASES)
def test_an_empty_mask_is_refused(name):
    k, mask, maps, basis = problem()
    kw = CASES[name] | {"mask": torch.zeros_like(mask), "maps": maps}
    if name == "subspace_cg":
        kw["arrays"] = {"basis": basis}
    with pytest.raises(ValueError, match=name):
        solvers.solve(name, k, **kw)


@pytest.mark.parametrize("scale", [1e-6, 1e6])
@pytest.mark.parametrize("name", CASES)
def test_the_result_scales_with_the_data(name, scale):
    k, mask, maps, basis = problem()
    kw = CASES[name] | {"mask": mask, "maps": maps, "tol": 0.0, "max_iter": 20}
    if name == "subspace_cg":
        kw["arrays"] = {"basis": basis}
    want = solvers.solve(name, k, **kw).image
    assert rel(solvers.solve(name, k * scale, **kw).image / scale, want) < 1e-5
