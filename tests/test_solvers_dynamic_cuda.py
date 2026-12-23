"""CUDA against host for the lane's methods: ``solver:irls``, ``solver:kt_focuss`` and
``solver:kt_blast`` (``precision_table.rs``). The bound is on the largest difference over the host image's peak."""

import pytest

torch = pytest.importorskip("torch")
from _dynamic_problems import lattice, low_resolution, moving
from _solver_problems import peak, rel
from spectramr_io import gpu, solvers

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
NAMES = ["irls", "kt_focuss"]


def problem(frames=5, h=33, w=25):
    """Three series, the last all zero; odd planes leave a padded weight in every item."""
    k, mask, maps, truth = moving(frames, h, w)
    return torch.stack([k, 1e3 * k.flip(0), 0 * k]), mask, maps, truth


def both(name, k, **kw):
    host = solvers.solve(name, k, **kw)
    dev = {n: v.cuda() if isinstance(v, torch.Tensor) else v for n, v in kw.items()}
    return host, solvers.solve(name, k.cuda(), **dev)


@pytest.mark.parametrize("p", [0.3, 0.5])
@pytest.mark.parametrize("baseline", [False, True])
@pytest.mark.parametrize("name", NAMES)
def test_a_method_agrees_with_the_host(name, baseline, p):
    k, mask, maps, truth = problem()
    kw = {"mask": mask, "maps": maps, "lam": 0.02, "p": p, "max_iter": 5, "tol": 0.0}
    if baseline:
        scale = torch.tensor([1.0, 1e3, 1.0])[:, None, None, None]
        kw["x_ref"] = scale * truth.mean(0, keepdim=True).expand(3, 5, -1, -1)
    host, dev = both(name, k, **kw)
    assert dev.image.is_cuda and dev.info["backend"] == "cuda"
    err = max(peak(d, h) for d, h in zip(dev.image[:2].cpu(), host.image[:2], strict=True))
    print(f"{name} p={p} baseline={baseline}: max |cuda - cpu| / peak = {err:.2e}")
    assert err <= 1e-4
    assert not dev.image[2].any() and dev.status() == host.status()
    assert torch.equal(dev.info["iterations"].cpu(), host.info["iterations"])
    a, b = dev.info["residual"].cpu(), host.info["residual"]
    assert torch.allclose(a, b, rtol=0.1, atol=1e-6, equal_nan=True)
    for key in ("data_residual", "objective", "lambda_absolute"):
        a, b = dev.info[key].cpu(), host.info[key]
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True), key


@pytest.mark.parametrize("name", NAMES)
def test_a_tolerance_stops_both_devices_at_the_same_test(name):
    k, mask, maps, _ = problem()
    kw = {"mask": mask, "maps": maps, "lam": 0.02, "tol": 1e-3, "max_iter": 50, "cg_iter": 20}
    host, dev = both(name, k[:2], **kw)
    assert set(host.status()) == {"converged"} and dev.status() == host.status()
    assert (dev.info["iterations"].cpu() - host.info["iterations"]).abs().max() <= 1
    assert peak(dev.image.cpu(), host.image) <= 1e-3


@pytest.mark.parametrize("name", NAMES)
def test_a_start_at_the_reference_agrees_with_the_host(name):
    k, mask, maps, truth = problem()
    mean = truth.mean(0, keepdim=True).expand_as(truth)
    kw = {"mask": mask, "maps": maps, "lam": 0.02, "max_iter": 5, "tol": 0.0}
    # The second is the reference in every other row only.
    half = truth.clone()
    half[..., ::2, :] = mean[..., ::2, :]
    kw |= {"x_ref": torch.stack([mean, mean]), "x_init": torch.stack([mean, half])}
    host, dev = both(name, k[:1].expand(2, -1, -1, -1, -1), **kw)
    for i in range(2):
        assert peak(dev.image[i].cpu(), host.image[i]) <= 1e-4
        assert rel(host.image[i], mean) > 1e-3


@pytest.mark.parametrize("baseline", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_kt_blast_agrees_with_the_host(shared, baseline):
    k, _, maps, truth = problem()
    mask = lattice(5, 25, 3, 0, 33)
    training = torch.stack([low_resolution(v, maps, 5) for v in k])
    training = training[:1] if shared else training
    kw = {"mask": mask, "maps": maps, "mu": 1e-3, "max_iter": 30, "tol": 0.0}
    if baseline:
        scale = torch.tensor([1.0, 1e3, 1.0])[:, None, None, None]
        kw["x_ref"] = 0.5 * scale * truth.mean(0, keepdim=True).expand(3, 5, -1, -1)
    k = k * mask[:, None]
    host = solvers.solve("kt_blast", k, arrays={"training": training}, **kw)
    dev = {n: v.cuda() if isinstance(v, torch.Tensor) else v for n, v in kw.items()}
    dev = solvers.solve("kt_blast", k.cuda(), arrays={"training": training.cuda()}, **dev)
    err = max(peak(d, h) for d, h in zip(dev.image[:2].cpu(), host.image[:2], strict=True))
    print(f"kt_blast shared={shared} baseline={baseline}: max |cuda - cpu| / peak = {err:.2e}")
    assert err <= 1e-4
    assert dev.status() == host.status() and dev.status()[2] == "no_signal"
    for key in ("data_residual", "objective", "lambda_absolute", "lipschitz"):
        a, b = dev.info[key].cpu(), host.info[key]
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True), key
