"""``solver:giraf``: a stationary point of its own objective, whose gradient autograd takes from the
lifted matrix written out in float64, and CUDA against the host. The Gram matrix and the gradient of
one step are held in Rust (``solvers/kspace/tests_giraf.rs``)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import peak, rel, synthetic
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
FLOOR = 1e-6


def points(h, w, keep=0.45, seed=0, centre=6):
    """Samples at random and a full centre."""
    m = (torch.rand(h, w, generator=torch.Generator().manual_seed(seed)) < keep).float()
    top, left = h // 2 - centre // 2, w // 2 - centre // 2
    m[top : top + centre, left : left + centre] = 1
    return m


def lifted(x, k, lifting):
    """Every wrapped ``k x k`` window of all coils of ``x (C, H, W)`` as a row, for ``gradient`` of
    ``k_h x`` above those of ``k_w x``."""
    h, w = x.shape[-2:]
    if lifting == "coils":
        blocks = [x]
    else:
        rows, cols = (torch.arange(n, dtype=torch.float64) / n - (n // 2) / n for n in (h, w))
        blocks = [x * rows[:, None], x * cols]
    shifted = [
        torch.stack([torch.roll(b, (-i, -j), (-2, -1)) for i in range(k) for j in range(k)])
        for b in blocks
    ]
    return torch.cat([s.flatten(0, 1).flatten(1).T for s in shifted])


def spectrum(x, k, lifting):
    t = lifted(x, k, lifting)
    return torch.linalg.eigvalsh(t.mH @ t)


@pytest.mark.parametrize("lifting", ["coils", "gradient"])
@pytest.mark.parametrize(
    ("p", "lam"), [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.0, 1e-3), (1.0, 0.05)]
)
def test_it_is_a_stationary_point_of_the_smoothed_schatten_norm(p, lam, lifting):
    """With a fixed ``epsilon`` the steps descend on ``1/2 ||M x - y||^2 + lam sum (s + e)^(p/2)``,
    the logarithm over 2 at ``p = 0``, ``s`` and ``e`` over the largest ``s`` of the first step."""
    full = synthetic(items=1, coils=3, h=24, w=20)[0]
    mask = points(24, 20)
    k = (full * mask).contiguous()
    kw = {"kernel": 4, "p": p, "lam": lam, "lifting": lifting, "epsilon": 0.02, "decay": 1.0}
    r = solvers.solve("giraf", k, mask=mask, max_iter=150, cg_iter=20, **kw)
    x = r.outputs["kspace"][0].to(torch.complex128).requires_grad_()
    y = k[0].to(torch.complex128)
    top = float(spectrum(y, 4, lifting)[-1])

    def gradient(at):
        s = spectrum(at, 4, lifting) / top + 0.02
        value = 0.5 * s.log().sum() if p == 0 else (s ** (p / 2)).sum()
        value = value * top * (lam or 1.0)
        if lam:
            value = value + 0.5 * (mask * (at - y)).abs().square().sum()
        g = torch.autograd.grad(value, at)[0]
        return g if lam else g * (1 - mask)

    start = y.clone().requires_grad_()
    left = float(gradient(x).norm() / gradient(start).norm())
    print(f"p={p} lam={lam} {lifting}: gradient {left:.1e} of that at the data")
    assert left < 1e-3
    assert r.status() == ["max_iter"] and float(r.info["residual"][0]) < 1e-3
    held = r.outputs["kspace"][0][:, mask.bool()]
    assert lam or torch.equal(held, k[0][:, mask.bool()])


def rectangles(n):
    """k-space of two rectangles from their Fourier transform, ``(1, 1, n, n)``: a piecewise
    constant image, not one of its samples."""
    k = torch.arange(n, dtype=torch.float64) - n // 2

    def side(low, high):
        turn = torch.polar(torch.ones(n, dtype=torch.float64), -torch.pi * k * (low + high))
        return (high - low) * torch.sinc(k * (high - low)) * turn

    one = side(0.15, 0.62)[:, None] * side(0.2, 0.78)
    two = side(0.38, 0.85)[:, None] * side(0.47, 0.7)
    return (one + 0.4 * two).to(torch.complex64)[None, None]


def test_smooth_coils_and_a_piecewise_constant_image_are_completed():
    full, _ = synthetic(items=1, coils=4, h=64, w=64)
    mask = points(64, 64, 0.4, centre=8)
    r = solvers.solve("giraf", full * mask, mask=mask, max_iter=40)
    err, zero = rel(r.outputs["kspace"], full), rel(full * mask, full)
    k = rectangles(64)
    got = {}
    for lifting in ("coils", "gradient"):
        kw = {"mask": mask, "max_iter": 40, "kernel": 9, "lifting": lifting}
        got[lifting] = rel(solvers.solve("giraf", k * mask, **kw).outputs["kspace"], k)
    print(f"coils {err:.4f} (zero-filled {zero:.3f}); edges {got} ({rel(k * mask, k):.3f})")
    assert err < 0.05 * zero
    assert got["gradient"] < 0.5 * got["coils"] < 0.5 * rel(k * mask, k)


def test_items_threads_and_scale():
    k, _ = synthetic(items=2, coils=3, h=32, w=28)
    mask = torch.stack([points(32, 28), points(32, 28, seed=4)])
    batch = torch.cat([k * mask[:, None], 0 * k[:1]])
    batch[1] *= 1e4
    masks = torch.cat([mask, mask[:1]])
    whole = solvers.solve("giraf", batch, mask=masks, kernel=4, threads=4)
    assert whole.status() == ["max_iter", "max_iter", "no_signal"]
    assert not whole.outputs["kspace"][2].any()
    for i in range(2):
        one = solvers.solve("giraf", batch[i], mask=masks[i], kernel=4, threads=1)
        assert torch.equal(one.outputs["kspace"], whole.outputs["kspace"][i])
    for scale in (1e-6, 1e6):
        small = solvers.solve("giraf", scale * batch[0], mask=masks[0], kernel=4)
        assert rel(small.outputs["kspace"] / scale, whole.outputs["kspace"][0]) < 1e-3


def test_refusals():
    k, _ = synthetic(items=1, coils=3, h=16, w=12)
    mask = points(16, 12)
    for kw, what in [
        ({"kernel": 7}, "kernel = 7 needs a plane of at least 13 x 13"),
        ({"p": 1.5}, "p must be at most 1"),
        ({"epsilon_min": 0.1 * FLOOR}, "epsilon_min"),
        ({"epsilon": 1e-5, "epsilon_min": 1e-4}, "epsilon_min must be at most epsilon"),
        ({"lifting": "rows"}, "lifting"),
        ({"decay": 0.5}, "decay"),
    ]:
        with pytest.raises(ValueError, match=f"giraf.*{what}"):
            solvers.solve("giraf", k * mask, mask=mask, **kw)


@CUDA
@pytest.mark.parametrize("kw", [{}, {"lifting": "gradient", "p": 0.5}, {"lam": 1e-4, "p": 1.0}])
def test_cuda_agrees_with_the_host(kw):
    k, _ = synthetic(items=2, coils=4, h=48, w=40)
    g = torch.Generator().manual_seed(7)
    k = k + 0.01 * k.abs().max() * torch.randn(k.shape, dtype=k.dtype, generator=g)
    mask = torch.stack([points(48, 40), points(48, 40, seed=4), points(48, 40)])
    data = torch.cat([k, 0 * k[:1]]) * mask[:, None]
    data[1] *= 1e3
    kw = {"max_iter": 10} | kw
    host = solvers.solve("giraf", data, mask=mask, **kw)
    dev = solvers.solve("giraf", data.cuda(), mask=mask.cuda(), **kw)
    a, b = dev.outputs["kspace"].cpu(), host.outputs["kspace"]
    errs = [peak(d, h) for d, h in zip(a[:2], b[:2], strict=True)]
    print(f"giraf {kw}: max |cuda - cpu| / peak = {max(errs):.2e}")
    assert dev.outputs["kspace"].is_cuda and max(errs) <= 1e-4 and not a[2].any()
    assert dev.status() == host.status()
    left, right = dev.info["residual"].cpu().numpy(), host.info["residual"].numpy()
    assert np.allclose(left, right, rtol=1e-2, atol=1e-6, equal_nan=True)
