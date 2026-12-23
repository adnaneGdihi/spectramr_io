"""``solver:pruno`` against the float64 NumPy fit of ``_pruno_reference``, on data with a planted
null space, on M4Raw against zero filling, ``grappa`` and ``spirit``, and CUDA against the host.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _pruno_reference import reference, singular_values
from _solver_problems import fft2c, m4raw, peak, rel, synthetic
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)


def columns(h, w, acs, r=2):
    m = torch.zeros(h, w)
    m[:, ::r] = 1
    m[:, w // 2 - acs // 2 : w // 2 - acs // 2 + acs] = 1
    return m


def planted(h=24, w=24, coils=4, seed=0):
    """Coil k-space ``h_c * image``, circular, ``h_c`` of 3 x 3 taps: an exact null space."""
    g = torch.Generator().manual_seed(seed)
    image = torch.randn(h, w, dtype=torch.complex64, generator=g)
    taps = torch.randn(coils, 3, 3, dtype=torch.complex64, generator=g)
    k = torch.zeros(coils, h, w, dtype=torch.complex64)
    for i in range(3):
        for j in range(3):
            k += taps[:, i, j, None, None] * torch.roll(image, (1 - i, 1 - j), (0, 1))
    return k


def rss(k):
    return fft2c(k, inverse=True).abs().square().sum(-3).sqrt()


def fill(y, mask, **kw):
    return solvers.solve("pruno", y, mask=mask, **kw).outputs["kspace"]


def test_an_exact_null_space_is_recovered():
    k = planted()
    mask = columns(24, 24, 12)
    out = fill(k * mask, mask, threshold=3e-3, max_iter=300, tol=1e-6)
    assert rel(out, k) < 1e-3 and rel(k * mask, k) > 0.3


@pytest.mark.parametrize("window", [(3, 3), (5, 3)])
def test_pruno_is_the_numpy_fit(window):
    k = planted(seed=1)
    g = torch.Generator().manual_seed(7)
    noise = torch.randn(k.shape, dtype=torch.complex64, generator=g)
    k = k + 0.02 * k.abs().mean() * noise
    mask = columns(24, 24, 14)
    y = k * mask
    # The centre block of the mask: columns 5 to 18 and the lattice column 4 before them.
    lines = mask[0].nonzero().flatten().tolist()
    lo = hi = 12
    while lo - 1 in lines:
        lo -= 1
    while hi + 1 in lines:
        hi += 1
    want = reference(y.numpy(), mask.numpy(), slice(lo, hi + 1), window, threshold=0.05)
    got = fill(
        y,
        mask,
        window_h=window[0],
        window_w=window[1],
        threshold=0.05,
        max_iter=400,
        tol=1e-6,
    ).numpy()
    err = float(np.abs(got - want).max() / np.abs(want).max())
    print(f"pruno {window}: {err:.2e} against numpy")
    assert err < 1e-3


def test_pruno_is_the_numpy_fit_on_an_odd_grid_and_sees_the_threshold():
    """22 x 27. The threshold is 5 % above a singular value of the calibration matrix, among those
    that a threshold 20 % off would count differently, and both such errors leave the bound."""
    k = planted(22, 27, seed=1)
    g = torch.Generator().manual_seed(7)
    k = k + 0.02 * k.abs().mean() * torch.randn(k.shape, dtype=torch.complex64, generator=g)
    mask = columns(22, 27, 17)
    y = k * mask
    lines = mask[0].nonzero().flatten().tolist()
    lo = hi = 13
    while lo - 1 in lines:
        lo -= 1
    while hi + 1 in lines:
        hi += 1
    block = y.numpy().astype(np.complex128)[..., lo : hi + 1]
    sigma = np.sort(singular_values(block, (5, 5)))
    threshold = 1.05 * float(sigma[len(sigma) // 2] / sigma[-1])
    want = reference(y.numpy(), mask.numpy(), slice(lo, hi + 1), (5, 5), threshold=threshold)

    def error(t):
        got = fill(y, mask, threshold=t, max_iter=400, tol=1e-6).numpy()
        return float(np.abs(got - want).max() / np.abs(want).max())

    errors = error(threshold), error(0.8 * threshold), error(1.2 * threshold)
    print(f"pruno 22 x 27, threshold {threshold:.4f}: {errors} against numpy")
    assert errors[0] < 1e-3 and min(errors[1:]) > 3e-3


def test_a_fully_sampled_plane_is_returned_converged():
    k = planted()
    r = solvers.solve("pruno", k, mask=torch.ones(24, 24))
    assert r.status() == "converged" or r.status() == ["converged"]
    assert torch.equal(r.outputs["kspace"], k)


def test_pruno_on_m4raw():
    k, _ = m4raw()
    mask = columns(256, 256, 24)
    y = k * mask
    out = {
        n: solvers.solve(n, y, mask=mask).outputs["kspace"] for n in ("grappa", "spirit", "pruno")
    }
    out["zero"] = y
    errors = {n: rel(rss(v), rss(k)) for n, v in out.items()}
    print(f"M4Raw R=2 RSS error: {errors}")
    assert errors["pruno"] < 0.8 * errors["zero"]
    assert errors["pruno"] < 1.1 * errors["grappa"]


def test_an_item_alone_and_in_a_batch_and_one_without_signal():
    mask = columns(24, 24, 12)
    a, b = planted() * mask, planted(seed=1) * mask
    batch = torch.stack([a, torch.zeros_like(a), b])
    whole = solvers.solve("pruno", batch, mask=mask)
    assert whole.status()[1] == "no_signal"
    out = whole.outputs["kspace"]
    assert not out[1].any()
    assert torch.equal(out[0], fill(a, mask)) and torch.equal(out[2], fill(b, mask))


def test_pruno_refusals():
    k, _ = synthetic()
    with pytest.raises(ValueError, match="pruno: requires mask"):
        solvers.solve("pruno", k)
    with pytest.raises(ValueError, match="centre"):
        fill(k, columns(64, 48, 0).roll(1, 1))
    with pytest.raises(ValueError, match="unknowns need as many"):
        fill(k, columns(64, 48, 6), window_h=23, window_w=23)
    # 2 * 33 - 1 > 64: tap differences would fold onto one position.
    with pytest.raises(ValueError, match="needs a plane of at least 65"):
        fill(k, columns(64, 48, 24), window_h=33)
    for threshold in (1.0, 1e-3):
        with pytest.raises(ValueError, match="threshold must be"):
            fill(k, columns(64, 48, 24), threshold=threshold)
    # Data of full rank has no null vector.
    g = torch.Generator().manual_seed(3)
    noise = torch.randn(4, 24, 24, dtype=torch.complex64, generator=g)
    with pytest.raises(ValueError, match="item 0 has no singular value"):
        fill(noise * columns(24, 24, 12), columns(24, 24, 12), threshold=3e-3)


@CUDA
def test_cuda_agrees_with_the_host():
    mask = columns(24, 24, 12)
    batch = torch.stack([planted(), planted(seed=1)]) * mask
    host = fill(batch, mask)
    dev = fill(batch.cuda(), mask.cuda())
    err = max(peak(d, h) for d, h in zip(dev.cpu(), host, strict=True))
    print(f"pruno: cuda against host {err:.2e}")
    assert err < 1e-3
