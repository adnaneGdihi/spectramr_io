"""CUDA against host for ``solver:constrained_sense``, ``solver:iht``, ``solver:nlcg``,
``solver:storm``, ``solver:storm_nufft`` (``precision_table.rs``) and the elastic net and cycle
spinning of ``l1_wavelet``. The bound is on the largest difference over the host image's peak."""

import pytest

torch = pytest.importorskip("torch")
from _dynamic_problems import moving, radial_problem
from _prior_problems import problem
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
    "iht": ("iht", {"lam": 0.05}),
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
    k, maps, traj, truth = radial_problem()
    graph = solvers.graph_laplacian(truth.flatten(1))
    k = torch.stack([k, 1e3 * k.flip(-1), 0 * k])
    held("storm_nufft", k, maps=maps, lam=0.1, arrays={"trajectory": traj, "laplacian": graph})


def test_the_graph_is_made_on_the_device():
    n = torch.randn(6, 9, generator=torch.Generator().manual_seed(0))
    got = solvers.graph_laplacian(n.cuda(), neighbours=2)
    assert got.is_cuda and torch.allclose(got.cpu(), solvers.graph_laplacian(n, neighbours=2))
