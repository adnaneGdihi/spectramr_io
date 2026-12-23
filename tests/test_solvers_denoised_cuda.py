"""CUDA against host for the methods that ask for a denoiser: ``solver:pnp_fista``,
``solver:pnp_admm`` and ``solver:red`` (``precision_table.rs``)."""

import pytest

torch = pytest.importorskip("torch")
from _denoisers import drive, smooth, soft_haar
from _solver_problems import line_mask, peak, synthetic
from spectramr_io import gpu, solvers

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
CASES = [
    ("pnp_fista", {"momentum": "none"}),
    ("pnp_fista", {"momentum": "nesterov"}),
    ("pnp_admm", {}),
    ("pnp_admm", {"dual_update": False}),
    ("red", {"lam": 0.3}),
    ("red", {"lam": 0.3, "form": "gradient"}),
]


def problem(h=32, w=24):
    """Three images, the last all zero."""
    k, maps = synthetic(items=3, coils=4, h=h, w=w)
    mask = line_mask(w, 2, 6).expand(3, h, w).contiguous()
    k = k * mask[:, None] * torch.tensor([1.0, 1e3, 0.0])[:, None, None, None]
    return k, {"mask": mask, "maps": maps}


def on(device, k, kw):
    return k.to(device), {n: v.to(device) for n, v in kw.items()}


@pytest.mark.parametrize(("name", "own"), CASES)
def test_a_method_agrees_with_the_host(name, own):
    k, kw = problem()
    host = drive(solvers.steps(name, k, max_iter=15, tol=0.0, **own, **kw), smooth)
    kd, kwd = on("cuda", k, kw)
    dev = drive(solvers.steps(name, kd, max_iter=15, tol=0.0, **own, **kwd), smooth)
    assert dev.image.is_cuda and dev.info["backend"] == "cuda"
    err = max(peak(d, h) for d, h in zip(dev.image[:2].cpu(), host.image[:2], strict=True))
    print(f"{name} {own}: max |cuda - cpu| / peak = {err:.2e}")
    assert err <= 1e-4
    assert not dev.image[2].any() and dev.status() == host.status()
    for key in ("data_residual", "lipschitz", "step", "rho", "lambda_absolute"):
        a, b = dev.info[key].cpu(), host.info[key]
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True), key


def test_a_haar_threshold_gives_l1_wavelet_on_the_device():
    k, kw = on("cuda", *problem())
    it = solvers.steps("pnp_fista", k, momentum="none", tol=0.0, max_iter=8, **kw)
    t = 0.01 * it.stat("data_scale") * it.stat("step")
    for n in range(1, 9):
        it.step(soft_haar(it.point, t))
        want = solvers.solve(
            "l1_wavelet", k, wavelet="haar", levels=1, lam=0.01, momentum="none",
            tol=0.0, max_iter=n, **kw,
        )  # fmt: skip
        assert peak(it.result().image[:2].cpu(), want.image[:2].cpu()) <= 1e-5, n


@pytest.mark.parametrize(("name", "own"), CASES)
def test_the_steps_neither_wait_for_the_device_nor_leave_it(name, own):
    """torch raises on any synchronisation it makes; the core reads nothing between the setup and
    the result. The point lies in the solve's workspace, so no image is copied."""
    k, kw = on("cuda", *problem())
    it = solvers.steps(name, k, max_iter=5, **own, **kw)
    before = torch.cuda.memory_allocated()
    torch.cuda.set_sync_debug_mode("error")
    try:
        while it.running:
            point = it.point
            assert point.untyped_storage().data_ptr() == it._work.untyped_storage().data_ptr()
            it.step(point.mul_(0.9))
    finally:
        torch.cuda.set_sync_debug_mode("default")
    del point
    assert torch.cuda.memory_allocated() == before


@pytest.mark.parametrize("name", ["pnp_fista", "pnp_admm"])
def test_a_view_of_the_point_is_copied_right(name):
    k, kw = on("cuda", *problem(h=32, w=32))
    out = []
    for own in (True, False):
        it = solvers.steps(name, k, max_iter=4, **kw)
        while it.running:
            it.step(it.point.mT.conj() if own else it.point.mT.conj().clone())
        out.append(it.result().image)
    assert torch.equal(*out)


def test_another_stream_is_refused():
    k, kw = on("cuda", *problem())
    it = solvers.steps("pnp_fista", k, max_iter=3, **kw)
    x = it.point.clone()
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(ValueError, match="stream"):
        it.step(x)
    assert it.step(x)
