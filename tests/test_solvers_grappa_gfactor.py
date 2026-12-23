"""``solver:grappa_gfactor`` against pseudo-replicas of a float64 NumPy lattice GRAPPA, its closed
forms, the SENSE map of ``sense_unfold``'s quality, and CUDA against the host.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import columns, m4raw, synthetic
from spectramr_io import gpu, solvers

CUDA = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
REPLICAS = 1000


def covariance(coils, seed=0):
    """A non-white Hermitian positive-definite ``(C, C)`` with unequal coil variances."""
    g = np.random.default_rng(seed)
    a = g.standard_normal((coils, coils)) + 1j * g.standard_normal((coils, coils))
    return a @ a.conj().T / coils + np.diag(np.linspace(0.2, 2.0, coils))


def fit(y, block, window, r):
    """``[(offsets, W)]`` for the classes of missing columns of an ``r``-fold column lattice from
    line 0: least squares without a ridge over the windows inside the columns ``block``."""
    wh, ww = window
    view = np.lib.stride_tricks.sliding_window_view(y[..., block], window, axis=(1, 2))
    cal = view.transpose(1, 2, 3, 4, 0).reshape(-1, wh * ww, len(y))
    out = []
    for j in range(1, r):
        dr, dc = np.indices(window).reshape(2, -1)
        dr, dc = dr - wh // 2, dc - ww // 2
        taps = np.flatnonzero((j + dc) % r == 0)
        a = cal[:, taps].reshape(len(cal), -1)
        w = np.linalg.lstsq(a, cal[:, wh * ww // 2], rcond=None)[0]
        out.append((j, [(dr[t], dc[t]) for t in taps], w))
    return out


def apply(lattice, weights, r):
    """The missing columns of ``lattice`` ``(N, C, h, w)`` filled, periodically."""
    out = lattice.copy()
    for j, offsets, w in weights:
        sources = np.stack([np.roll(lattice, (-dr, -dc), (-2, -1)) for dr, dc in offsets], 1)
        sources = sources[..., j::r]  # (N, taps, C, h, w')
        out[..., j::r] = np.einsum("ntchw,tcd->ndhw", sources, w.reshape(len(offsets), -1, w.shape[1]))
    return out


def images(k):
    return np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )


def pseudo_replica(weights, sens, psi, r, replicas=REPLICAS, seed=5):
    """``std(accelerated) / (std(full) sqrt(r))`` per pixel over ``replicas`` of k-space noise of
    coil covariance ``psi``; the full-sampled std is exact, so the relative standard error of a
    pixel is ``1 / (2 sqrt(replicas))``."""
    g = np.random.default_rng(seed)
    low = np.linalg.cholesky(psi)
    p = sens.conj()
    full = np.einsum("chw,cd,dhw->hw", p, psi, p.conj()).real
    coils, h, w = sens.shape
    total = np.zeros((h, w))
    for at in range(0, replicas, 100):
        n = min(100, replicas - at)
        white = g.standard_normal((2, n, coils, h, w))
        noise = np.einsum("cd,ndhw->nchw", low, (white[0] + 1j * white[1]) / np.sqrt(2))
        lattice = np.zeros_like(noise)
        lattice[..., ::r] = noise[..., ::r]
        combined = (images(apply(lattice, weights, r)) * p).sum(1)
        total += (np.abs(combined) ** 2).sum(0)
    return np.sqrt(total / replicas / full / r)


def centre_run(mask):
    """The fully sampled columns through the centre."""
    full = mask.numpy().astype(bool).all(0)
    a = b = len(full) // 2
    while full[a - 1]:
        a -= 1
    while full[b + 1]:
        b += 1
    return slice(a, b + 1)


def compare(y, sens, mask, block, psi, r, window):
    """The map of the solver against the pseudo-replica of the same fit, on the object."""
    k = y * mask
    got = solvers.solve(
        "grappa_gfactor",
        k,
        mask=mask,
        maps=sens[None],
        lam=0.0,
        window_h=window[0],
        window_w=window[1],
        arrays={"noise_covariance": torch.from_numpy(psi.astype(np.complex64))},
    ).outputs["g_factor"]
    g = got[0].numpy()
    weights = fit(k[0].numpy().astype(np.complex128), block, window, r)
    ref = pseudo_replica(weights, sens.numpy().astype(np.complex128), psi, r)
    power = (np.abs(sens.numpy()) ** 2).sum(0)
    ratio = (g / ref)[power > 0.1 * power.max()]
    print(
        f"R={r}: g median {np.median(g):.3f} max {g.max():.3f}; analytic / pseudo-replica mean "
        f"{ratio.mean():.5f} rms {ratio.std():.4f} (expected {0.5 / np.sqrt(REPLICAS):.4f})"
    )
    assert abs(ratio.mean() - 1) < 0.005
    assert np.sqrt(((ratio - 1) ** 2).mean()) < 1.3 * 0.5 / np.sqrt(REPLICAS)
    return g


@pytest.mark.parametrize("r", [2, 3])
def test_it_is_the_pseudo_replica_of_the_same_kernels(r):
    k, maps = synthetic(items=1, coils=4, h=32, w=48)
    g = torch.Generator().manual_seed(3)
    k = k + 0.02 * k.abs().max() * torch.randn(k.shape, dtype=k.dtype, generator=g)
    # Every r-th column from line 0, as the NumPy lattice, and a full centre.
    mask = torch.zeros(32, 48)
    mask[:, ::r] = 1
    mask[:, 18:30] = 1
    compare(k, maps[0], mask, centre_run(mask), covariance(4), r, (3, 2 * r + 1))


def test_m4raw_against_the_pseudo_replica():
    k, maps = m4raw()
    k, maps = k[..., ::4, ::4].contiguous(), maps[..., ::4, ::4].contiguous()
    mask = columns(64, 2, 24, 64)
    compare(k, maps[0], mask, centre_run(mask), covariance(4, 1), 2, (3, 5))


def test_without_acceleration_it_is_one():
    k, maps = synthetic(items=2, coils=3, h=24, w=20)
    one = solvers.solve(
        "grappa_gfactor", k, mask=torch.ones(24, 20), maps=maps,
        arrays={"noise_covariance": torch.from_numpy(covariance(3).astype(np.complex64))},
    ).outputs["g_factor"]
    np.testing.assert_allclose(one.numpy(), 1.0, rtol=1e-6)


def test_one_coil_without_a_usable_kernel():
    """A kernel that returns zero leaves ``p`` alone: ``g = 1 / R``, the closed form of one coil."""
    k, _ = synthetic(items=2, coils=1, h=24, w=48)
    mask = columns(48, 2, 12, 24)
    ones = torch.ones(2, 1, 24, 48, dtype=torch.complex64)
    out = solvers.solve("grappa_gfactor", k * mask, mask=mask, maps=ones, lam=1e12)
    g = out.outputs["g_factor"]
    np.testing.assert_allclose(g.numpy(), 0.5, rtol=1e-5)


def test_refusals():
    k, maps = synthetic(items=1, coils=3, h=32, w=32)
    mask = columns(32, 2, 12)
    k = k * mask
    bad = torch.eye(3, dtype=torch.complex64)
    bad[0, 1] = 1
    for psi, what in ((bad, "Hermitian"), (-torch.eye(3, dtype=torch.complex64), "Hermitian")):
        with pytest.raises(ValueError, match=what):
            solvers.solve("grappa_gfactor", k, mask=mask, arrays={"noise_covariance": psi})
    with pytest.raises(ValueError, match="noise_covariance"):
        solvers.solve(
            "grappa_gfactor", k, mask=mask,
            arrays={"noise_covariance": torch.eye(2, dtype=torch.complex64)},
        )


@CUDA
def test_cuda_gives_the_host_map():
    k, maps = synthetic(items=2, coils=4, h=64, w=48)
    mask = columns(48, 3, 16, 64)
    psi = torch.from_numpy(covariance(4).astype(np.complex64))
    for kw in ({}, {"maps": maps, "arrays": {"noise_covariance": psi}}):
        host = solvers.solve("grappa_gfactor", k * mask, mask=mask, **kw).outputs["g_factor"]
        kw = {key: v.cuda() if key == "maps" else v for key, v in kw.items()}
        if "arrays" in kw:
            kw["arrays"] = {"noise_covariance": psi.cuda()}
        dev = solvers.solve("grappa_gfactor", (k * mask).cuda(), mask=mask.cuda(), **kw)
        got = dev.outputs["g_factor"].cpu()
        assert (got - host).abs().max() <= 1e-4 * host.abs().max()


def test_the_kernels_of_grappa_amplify_noise_as_the_map_says():
    """``grappa`` itself on M4Raw plus noise that leaves its calibration block alone, so every
    replica fits the same kernels. ``pseudo_replica`` cannot do this: ``grappa`` calibrates on the
    data it is given. The noise is missing from the ``f`` of the lattice columns inside the block,
    so ``std = g sqrt(R (1 - f))`` of the fully sampled std; columns beside the block see a little
    less."""
    k, maps = m4raw()
    r, acs, replicas = 2, 24, 120
    mask = columns(256, r, acs, 256)
    block = centre_run(mask)
    lattice = torch.arange(0, 256, r)
    f = float(((lattice >= block.start) & (lattice < block.stop)).float().mean())
    g = solvers.solve("grappa_gfactor", k * mask, mask=mask, maps=maps).outputs["g_factor"][0]
    signal = solvers.solve("grappa", k * mask, mask=mask).outputs["kspace"]
    scale = 0.01 * float(k.abs().max())
    free = mask.clone()
    free[:, block] = 0
    gen = torch.Generator().manual_seed(7)
    total = torch.zeros(256, 256, dtype=torch.float64)
    for _ in range(replicas // 8):
        noise = scale * torch.randn((8, *k.shape[1:]), dtype=k.dtype, generator=gen)
        noisy = (k + noise * free) * mask
        out = solvers.solve("grappa", noisy, mask=mask).outputs["kspace"]
        image = images((out - signal).numpy()) * maps.numpy().conj()
        total += torch.from_numpy((np.abs(image.sum(1)) ** 2).sum(0))
    full = scale * maps[0].abs().square().sum(0).sqrt()
    got = (total / replicas).sqrt().float() / full / (r * (1 - f)) ** 0.5
    inside = full > 0.3 * full.max()
    ratio = (got / g)[inside]
    print(f"grappa replicas / map: mean {ratio.mean():.4f} std {ratio.std():.4f}")
    assert abs(float(ratio.mean()) - 1) < 0.03


def test_it_is_of_the_size_of_the_sense_map():
    """SENSE with the measured maps and GRAPPA from its block are two estimators on one lattice:
    their maps are of one size and rise in the same places, not equal."""
    k, maps = m4raw()
    lattice = columns(256, 2, 0, 256)
    sense = solvers.solve("sense_unfold", k * lattice, mask=lattice, maps=maps)
    sense = sense.outputs["gfactor"][0]
    mask = columns(256, 2, 24, 256)
    g = solvers.solve("grappa_gfactor", k * mask, mask=mask, maps=maps).outputs["g_factor"][0]
    power = maps[0].abs().square().sum(0)
    inside = (power > 0.5 * power.max()) & (sense > 0)
    a, b = g[inside], sense[inside]
    corr = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    print(f"GRAPPA g median {a.median():.3f}, SENSE {b.median():.3f}, correlation {corr:.2f}")
    assert 0.7 < float(a.median() / b.median()) < 1.3 and corr > 0.5
