"""CUDA against host for ``solver:constrained_sense``, ``solver:iht``, ``solver:nlcg``,
``solver:storm``, ``solver:storm_nufft`` (``precision_table.rs``) and the elastic net and cycle
spinning of ``l1_wavelet``. The bound is on the largest difference over the host image's peak."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _dynamic_problems import moving, scattered_problem
from _prior_problems import details, haar, iht_steps, problem, system
from _solver_problems import on_cuda, peak
from spectramr_io import gpu, solvers

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


def held(name, k, **kw):
    kw = {"max_iter": 60, "tol": 0.0} | kw
    host, dev = solvers.solve(name, k, **kw), solvers.solve(name, k.cuda(), **on_cuda(kw))
    assert dev.image.is_cuda and dev.info["backend"] == "cuda"
    err = max(peak(d, h) for d, h in zip(dev.image[:2].cpu(), host.image[:2], strict=True))
    print(f"{name}: max |cuda - cpu| / peak = {err:.2e}")
    assert err <= 1e-4
    assert not dev.image[2].any() and dev.status() == host.status()
    for key in ("data_residual", "objective", "lambda_absolute"):
        a, b = dev.info[key].cpu(), host.info[key]
        assert torch.allclose(a, b, rtol=1e-3, atol=1e-6, equal_nan=True), key


IMAGE = {
    "nlcg": ("nlcg", {"lam": 0.02}),
    "elastic_net": ("l1_wavelet", {"lam": 0.02, "mu": 0.1}),
    "cycle_spinning": ("l1_wavelet", {"lam": 0.02, "shift": "random", "seed": 3}),
    "real": ("constrained_sense", {"values": "real"}),
    "nonneg": ("constrained_sense", {"values": "nonneg", "upper": 1.1}),
}


def series(h, w):
    k, mask, maps, truth = problem(h=h, w=w)
    return torch.cat([k, 1e3 * k.flip(-1) * mask, 0 * k]), mask, maps, truth


@pytest.mark.parametrize("case", IMAGE)
def test_an_image_prior_agrees_with_the_host(case):
    name, kw = IMAGE[case]
    k, mask, maps, _ = series(40, 24)
    held(name, k, mask=mask, maps=maps, **kw)


def test_iht_agrees_with_the_host_where_no_detail_is_near_the_threshold():
    """The threshold is a jump, so a detail at it may end on either side."""
    k, mask, maps, _ = problem()
    a, y = system(k, mask, maps)
    basis, steps = (haar(16, 2), details(16, 2)), 60
    kw = {"lam": 0.05, "wavelet": "haar", "levels": 2, "mask": mask, "maps": maps}
    size = 1 / float(solvers.solve("iht", k, max_iter=1, **kw).info["lipschitz"][0])
    margin = iht_steps(a, y, 0.05 * np.abs(a.conj().T @ y).max(), size, basis, steps)[1]
    print(f"iht: smallest distance from the threshold {margin:.1e} of it")
    assert margin > 1e-5
    held("iht", torch.cat([k, 1024 * k, 0 * k]), max_iter=steps, **kw)


@pytest.mark.parametrize("name", ["support", "laplacian"])
def test_a_wrong_array_is_refused(name):
    k, mask, maps, truth = problem()
    bad = torch.full_like(truth, 0.5).float()
    kw = {"mask": mask, "maps": maps}
    method, match = "constrained_sense", "support must be 0 or 1"
    if name == "laplacian":
        k, mask, maps, _ = moving(4, 16, 12)
        kw, method, match = {"mask": mask, "maps": maps, "lam": 0.1}, "storm", "semi-definite"
        bad = (torch.ones(4, 4) - torch.eye(4)).to(torch.complex64)
    with pytest.raises(ValueError, match=match):
        solvers.solve(method, k.cuda(), arrays={name: bad.cuda()}, **on_cuda(kw))


@pytest.mark.parametrize("shared", [False, True])
def test_the_arrays_of_a_constraint_agree_with_the_host(shared):
    k, mask, maps, truth = series(33, 25)
    phase = torch.polar(torch.ones_like(truth), 0.5 * truth).to(torch.complex64)
    arrays = {"support": (truth > 0).float(), "phase": phase}
    if not shared:
        arrays = {n: torch.stack([v, v.flip(0), v]) for n, v in arrays.items()}
    held("constrained_sense", k, mask=mask, maps=maps, values="phase", arrays=arrays)


def test_storm_agrees_with_the_host():
    k, mask, maps, truth = moving(5, 33, 25)
    graph = solvers.graph_laplacian(truth.flatten(1), neighbours=2)
    k = torch.stack([k, 1e3 * k.flip(-3), 0 * k])
    held("storm", k, mask=mask, maps=maps, lam=0.1, arrays={"laplacian": graph})


def test_storm_nufft_agrees_with_the_host():
    """On scattered samples (condition 11). On 7 spokes the system is singular, and the host itself
    is 2.5e-3 from float64 CG after 60 iterations."""
    k, maps, traj, truth = scattered_problem(5, 17, 13)
    graph = solvers.graph_laplacian(truth.flatten(1))
    k = torch.stack([k, 1e3 * k.flip(-1), 0 * k])
    kw = {"maps": maps, "arrays": {"trajectory": traj, "laplacian": graph}}
    held("storm_nufft", k, lam=0.1, **kw)
    # The bound sees 1 % of the weight, and rounding of the data stays far below it.
    noise = torch.randn(k.shape, generator=torch.Generator().manual_seed(0))
    calls = [(k, 0.1), (k, 0.101), (k * (1 + 6e-8 * noise), 0.1)]
    x, wrong, near = (solvers.solve("storm_nufft", y, lam=v, **kw).image[0] for y, v in calls)
    assert peak(wrong, x) > 1e-4 and peak(near, x) < 1e-5


def test_the_graph_is_made_on_the_device():
    n = torch.randn(6, 9, generator=torch.Generator().manual_seed(0))
    got = solvers.graph_laplacian(n.cuda(), neighbours=2)
    assert got.is_cuda and torch.allclose(got.cpu(), solvers.graph_laplacian(n, neighbours=2))
