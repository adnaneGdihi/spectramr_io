"""``solver:spirit_pocs`` and ``solver:l1_spirit`` against the NumPy kernel fit of the SPIRiT
tests: the fixed point of a cycle, one L1 cycle written out, M4Raw, and CUDA against the host.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import columns, fft2c, m4raw, peak, rel, rss, synthetic
from spectramr_io import gpu, solvers
from test_solvers_kspace import centre_columns, error, spirit_kernels

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


def solve(name, y, mask, **kw):
    return solvers.solve(name, y, mask=mask, **kw)


def predicted(x, weights):
    """``(G - I) x`` on coil k-space ``(C, h, w)``, the sums periodic."""
    x = x.astype(np.complex128)
    return np.stack(
        [
            sum(
                w[c][a, b] * np.roll(x[c], (2 - a, 2 - b), (0, 1))
                for c in range(len(x))
                for a in range(5)
                for b in range(5)
            )
            for w in weights
        ]
    )


def test_a_cycle_leaves_the_fixed_point_where_it_is():
    k, _ = synthetic(items=1, h=64, w=48)
    mask = columns(48, 2, 16, 64)
    y = k * mask
    r = solve("spirit_pocs", y, mask, max_iter=500, tol=1e-6)
    x = r.outputs["kspace"][0].numpy()
    free = 1 - mask.numpy()
    step = free * predicted(x, spirit_kernels(k[0].numpy(), centre_columns(mask)))
    end = np.linalg.norm(step) / np.linalg.norm(x)
    print(f"spirit_pocs: numpy fixed-point residual {end:.2e}, {r.status()}")
    assert r.status() == ["converged"] and end < 1e-4
    held = mask.bool()
    assert rel(r.outputs["kspace"][..., held], k[..., held]) < 1e-5


def haar(m, inverse=False):
    """One periodic Haar level on the last two axes."""
    for axis in (-2, -1):
        v = np.moveaxis(m, axis, -1)
        n = v.shape[-1] // 2
        out = np.empty_like(v)
        if inverse:
            out[..., 0::2] = (v[..., :n] + v[..., n:]) / np.sqrt(2)
            out[..., 1::2] = (v[..., :n] - v[..., n:]) / np.sqrt(2)
        else:
            out[..., :n] = (v[..., 0::2] + v[..., 1::2]) / np.sqrt(2)
            out[..., n:] = (v[..., 0::2] - v[..., 1::2]) / np.sqrt(2)
        m = np.moveaxis(out, -1, axis)
    return m


def image(k, inverse=True):
    return fft2c(torch.from_numpy(np.ascontiguousarray(k, np.complex64)), inverse=inverse).numpy()


def test_one_l1_cycle_is_the_formula():
    k, _ = synthetic(items=1, h=64, w=48, seed=2)
    mask = columns(48, 2, 16, 64)
    y = (k * mask)[0].numpy()
    lam = 0.01
    got = solve("l1_spirit", k * mask, mask, lam=lam, wavelet="haar", levels=1, max_iter=1, tol=0)
    weights = spirit_kernels(k[0].numpy(), centre_columns(mask))
    m = image(y + predicted(y, weights))
    coef = haar(m)
    size = np.sqrt((np.abs(coef) ** 2).sum(0))
    keep = np.maximum(1 - lam * np.abs(image(y)).max() / np.maximum(size, 1e-30), 0)
    keep[:32, :24] = 1
    x = image(haar(coef * keep, inverse=True), inverse=False)
    want = np.where(mask.numpy() > 0, y, x)
    err = float(np.abs(got.outputs["kspace"][0].numpy() - want).max() / np.abs(want).max())
    print(f"l1_spirit one cycle: {err:.2e} against numpy")
    assert err < 1e-4 and keep.min() < 1


def test_m4raw():
    k, _ = m4raw()
    g = torch.Generator().manual_seed(0)
    lines = torch.rand(256, generator=g) < 0.4
    lines[128 - 12 : 128 + 12] = True
    for name, mask in (
        ("uniform", columns(256, 2, 24, 256)),
        ("random", lines.float().repeat(256, 1)),
    ):
        y = k * mask
        truth = rss(k)
        errors = {"zero": error(rss(y), truth)}
        for n in ("spirit", "spirit_pocs", "l1_spirit"):
            errors[n] = error(rss(solve(n, y, mask).outputs["kspace"]), truth)
        print(f"M4Raw {name}: {errors}")
        assert errors["spirit_pocs"] < errors["zero"] and errors["l1_spirit"] < errors["zero"]


@pytest.mark.parametrize("name", ["spirit_pocs", "l1_spirit"])
def test_a_diverging_item_says_so_and_keeps_its_best_iterate(name):
    """A validation M4Raw slice with a random line mask: the change falls to about the 12th cycle
    and then rises; run on, the error reaches 1087."""
    k, _ = m4raw()
    g = torch.Generator().manual_seed(0)
    lines = torch.rand(256, generator=g) < 0.4
    lines[128 - 12 : 128 + 12] = True
    mask = lines.float().repeat(256, 1)
    truth = rss(k)
    r = solve(name, k * mask, mask, max_iter=100)
    err = error(rss(r.outputs["kspace"]), truth)
    print(f"{name} diverging: {r.status()} after {r.info['iterations']}, error {err:.3f}")
    assert r.status() == ["diverged"] and r.info["iterations"].item() < 40
    assert err < error(rss(k * mask), truth)
    # A batch gives each item the same bits, the diverging one beside one that does not.
    calm = columns(256, 2, 24, 256)
    both = solve(
        name,
        torch.cat([k, k]) * torch.stack([mask, calm])[:, None],
        torch.stack([mask, calm]),
        max_iter=100,
    )
    assert both.status()[0] == "diverged" and both.status()[1] != "diverged"
    assert torch.equal(both.outputs["kspace"][0], r.outputs["kspace"][0])


@pytest.mark.parametrize("name", ["spirit_pocs", "l1_spirit"])
def test_batches_empty_items_and_refusals(name):
    k, _ = synthetic(items=2)
    mask = columns(48, 2, 16, 64)
    batch = torch.stack([k[0], torch.zeros_like(k[0]), k[1]]) * mask
    r = solve(name, batch, mask)
    assert r.status()[1] == "no_signal" and not r.outputs["kspace"][1].any()
    for i in (0, 2):
        one = solve(name, batch[i], mask).outputs["kspace"]
        assert torch.equal(one, r.outputs["kspace"][i])
    with pytest.raises(ValueError, match="requires mask"):
        solvers.solve(name, k)
    with pytest.raises(ValueError, match="must be odd"):
        solve(name, k, mask, window_h=4)


@CUDA
@pytest.mark.parametrize("name", ["spirit_pocs", "l1_spirit"])
def test_cuda_agrees_with_the_host(name):
    k, _ = synthetic(items=2, coils=5)
    mask = columns(48, 2, 16, 64)
    y = k * mask
    host = solve(name, y, mask, max_iter=10, tol=0).outputs["kspace"]
    dev = solve(name, y.cuda(), mask.cuda(), max_iter=10, tol=0).outputs["kspace"]
    err = max(peak(d, h) for d, h in zip(dev.cpu(), host, strict=True))
    print(f"{name}: cuda against host {err:.2e}")
    assert err < 1e-4
