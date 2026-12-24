"""``kt_pca`` against the closed form of its weighted least squares in float64 with a basis from an
SVD, against ``kt_blast`` where the components are the Fourier modes, and CUDA against the host."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _dynamic_problems import Dense, frames_dft, lattice, tsao
from _solver_problems import on_cuda, peak, rel, synthetic
from spectramr_io import gpu, solvers
from test_solvers_kt_blast import SMALL, problem

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


def components(series, k):
    """The first ``k`` left singular vectors of ``(frames, pixels)``, float64."""
    x = series.to(torch.complex128).reshape(len(series), -1)
    return torch.linalg.svd(x, full_matrices=False)[0][:, :k]


def bolus(accel, rank=2, frames=8, h=24, w=20, noise=0.0):
    """Pixels that follow ``rank`` uptake curves, which no few Fourier modes describe, on a k-t
    lattice without a centre: ``(kspace, mask, maps, truth)``."""
    maps = synthetic(items=1, coils=4, h=h, w=w)[1]
    t = torch.arange(frames, dtype=torch.float64)
    curves = [torch.exp(-((t - 2 - 3 * j) ** 2) / (1 + j)) * (1 + 0.3j * t) for j in range(rank)]
    g = torch.Generator().manual_seed(2)
    where = torch.randn(rank, h, w, dtype=torch.complex128, generator=g)
    truth = torch.einsum("jt,jhw->thw", torch.stack(curves).to(torch.complex128), where)
    k = Dense(maps[:1] * truth[:, None], torch.ones(frames, h, w), maps).forward(truth)
    k = k + noise * k.abs().max() * torch.randn(k.shape, dtype=k.dtype, generator=g)
    mask = lattice(frames, w, accel, 0, h)
    return (k * mask[:, None]).to(torch.complex64), mask, maps, truth.to(torch.complex64)


@pytest.mark.parametrize("baseline", [False, True])
@pytest.mark.parametrize("k_of", [None, 2])
def test_it_is_the_closed_form_with_the_basis_of_an_svd(k_of, baseline):
    k, mask, maps, _, training = problem(accel=3, centre=0, **SMALL)
    training = training * torch.polar(torch.ones(4, 1, 1), torch.arange(4.0)[:, None, None])
    kw = {"x_ref": training.mean(0, keepdim=True).expand(4, -1, -1).contiguous()}
    kw = kw if baseline else {}
    call = {"mask": mask, "maps": maps, "arrays": {"training": training}, "components": k_of} | kw
    r = solvers.solve("kt_pca", k, mu=1e-3, tol=1e-7, max_iter=400, **call)
    phi = components(training - kw.get("x_ref", 0), k_of or 4)
    series = (training - kw.get("x_ref", 0)).to(torch.complex128).reshape(4, -1)
    top = float((phi.conj().T @ series).abs().max())
    mu = 1e-3 * float(r.info["lipschitz"].max()) * top**2
    assert float(r.info["lambda_absolute"].max()) == pytest.approx(mu, rel=1e-5)
    want = tsao(k, mask, maps, training, mu, kw.get("x_ref"), phi)
    err = rel(r.image, want)
    print(f"components={k_of} x_ref={baseline}: {err:.2e} against the closed form")
    assert err < 1e-4


def test_components_that_are_fourier_modes_give_kt_blast():
    k, mask, maps, _, _ = problem(accel=4)
    g = torch.Generator().manual_seed(4)
    modes = torch.randint(0, 8, (32, 24), generator=g)
    size = (1 + modes) * torch.randn(32, 24, dtype=torch.complex64, generator=g)
    training = frames_dft(torch.nn.functional.one_hot(modes, 8).permute(2, 0, 1) * size, True)
    kw = {"mask": mask, "maps": maps, "mu": 1e-4, "arrays": {"training": training.contiguous()}}
    kw |= {"tol": 1e-7, "max_iter": 400}
    a, b = (solvers.solve(name, k, **kw) for name in ("kt_pca", "kt_blast"))
    assert rel(a.image, b.image) < 1e-5


@pytest.mark.parametrize("accel", [2, 4])
def test_a_series_in_the_span_of_its_components_is_recovered(accel):
    """Noiseless, two curves, their images unknown to the prior except in energy."""
    k, mask, maps, truth = bolus(accel)
    kw = {"mask": mask, "maps": maps, "arrays": {"training": truth}, "mu": 1e-10}
    r = solvers.solve("kt_pca", k, components=2, tol=1e-7, max_iter=2000, **kw)
    alone = solvers.solve("cg_sense", k, mask=mask, maps=maps, mu=1e-10, max_iter=2000)
    print(f"R={accel}: {rel(r.image, truth):.2e}, cg_sense {rel(alone.image, truth):.2e}")
    assert rel(r.image, truth) < 1e-3


def test_items_have_their_own_components():
    k, mask, maps, _, training = problem()
    kw = {"mask": mask, "maps": maps, "mu": 1e-3, "components": 3}
    batch = torch.stack([k, 300 * k.flip(1), 0 * k])
    own = torch.stack([training, 300 * training.flip(0), 0 * training])
    whole = solvers.solve("kt_pca", batch, arrays={"training": own}, threads=4, **kw)
    assert whole.status() == ["converged", "converged", "no_signal"]
    assert not whole.image[2].any()
    for i in range(2):
        one = solvers.solve("kt_pca", batch[i], arrays={"training": own[i]}, threads=1, **kw)
        assert torch.equal(one.image, whole.image[i])
    small = solvers.solve("kt_pca", 1e-6 * k, arrays={"training": 1e6 * training}, **kw)
    assert rel(1e6 * small.image, whole.image[0]) < 1e-4


def test_refusals():
    k, mask, maps, _, training = problem()
    kw = {"mask": mask, "maps": maps, "mu": 1e-3}
    with pytest.raises(ValueError, match="kt_pca: requires the array training"):
        solvers.solve("kt_pca", k, **kw)
    with pytest.raises(ValueError, match="kt_pca: components must be at most the 8 frames"):
        solvers.solve("kt_pca", k, arrays={"training": training}, components=9, **kw)
    with pytest.raises(ValueError, match="kt_pca: the training data of item 0"):
        solvers.solve("kt_pca", k, arrays={"training": 0 * training}, **kw)
    fixed = kw | {"mask": mask[:1].expand_as(mask).contiguous()}
    with pytest.raises(ValueError, match="off_kt_lattice"):
        solvers.solve("kt_pca", k, arrays={"training": training}, strict=True, **fixed)


@CUDA
@pytest.mark.parametrize("k_of", [None, 3])
def test_cuda_agrees_with_the_host(k_of):
    k, mask, maps, _, training = problem()
    g = torch.Generator().manual_seed(6)
    turned = training * torch.randn(8, 1, 1, dtype=torch.complex64, generator=g)
    data = torch.stack([k, 1e3 * k.flip(1), 0 * k])
    own = torch.stack([training, 1e3 * turned, 0 * training])
    kw = {"mask": mask, "maps": maps, "mu": 1e-3, "components": k_of, "max_iter": 30, "tol": 0.0}
    kw["arrays"] = {"training": own}
    host = solvers.solve("kt_pca", data, **kw)
    dev = solvers.solve("kt_pca", data.cuda(), **on_cuda(kw))
    errs = [peak(d, h) for d, h in zip(dev.image[:2].cpu(), host.image[:2], strict=True)]
    print(f"kt_pca components={k_of}: max |cuda - cpu| / peak = {max(errs):.2e}")
    assert dev.image.is_cuda and max(errs) <= 1e-4 and not dev.image[2].any()
    assert dev.status() == host.status()
    for key in ("residual", "data_residual", "objective", "lambda_absolute"):
        a, b = dev.info[key].cpu().numpy(), host.info[key].numpy()
        assert np.allclose(a, b, rtol=1e-3, atol=1e-6, equal_nan=True), key
