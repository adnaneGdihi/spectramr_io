"""``cadzow``, ``hsvd``, ``mppca``, ``loraks``, ``clear`` and ``mussels`` against float64 NumPy
implementations written from the publications, on both devices."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _loraks_reference import loraks_step, mean_over, real_s, smooth_phase, truncate
from _solver_problems import fft2c, line_mask, rel
from spectramr_io import gpu, solvers

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not (torch.cuda.is_available() and gpu.available()),
            reason="needs a CUDA device and a --features cuda wheel",
        ),
    ),
]


def cnoise(shape, seed):
    g = np.random.default_rng(seed)
    return (g.standard_normal(shape) + 1j * g.standard_normal(shape)) / np.sqrt(2)


def t(x):
    return torch.from_numpy(np.ascontiguousarray(x).astype(np.complex64))


def positions(shape, window):
    """For every Hankel entry, the (channel, row, column) of the sample it holds."""
    (c, h, w), (kh, kw) = shape, window
    at = [
        [(ch, p + a, q + b) for ch in range(c) for a in range(kh) for b in range(kw)]
        for p in range(h - kh + 1)
        for q in range(w - kw + 1)
    ]
    return tuple(np.moveaxis(np.array(at), -1, 0))


def project(x, window, rank):
    """One Cadzow step on ``(channels, h, w)``."""
    at = positions(x.shape, window)
    total, count = mean_over(x.shape, at, truncate(x[at], rank))
    return total / count


def decays(n, poles, amplitudes):
    return sum(a * z ** np.arange(n) for z, a in zip(poles, amplitudes, strict=True))


def fid(n=96, dt=5e-4, noise=0.0, seed=0):
    """Three Lorentzians: frequencies and linewidths in Hz."""
    f, lw = np.array([-310.0, 40.0, 420.0]), np.array([12.0, 30.0, 8.0])
    a = np.array([1.0, 2.5 * np.exp(0.7j), 0.6 * np.exp(-2.0j)])
    z = np.exp((2j * np.pi * f - np.pi * lw) * dt)
    return decays(n, z, a) + noise * cnoise(n, seed), (f, lw, a)


@pytest.mark.parametrize("device", DEVICES)
def test_cadzow_matches_the_numpy_iteration(device):
    y = np.stack([np.stack([fid(noise=0.05, seed=s)[0] for s in (k, k + 1)]) for k in (1, 5)])
    y = y[:, :, None].astype(np.complex64)
    r = solvers.solve("cadzow", t(y).to(device), rank=3, max_iter=6)
    for i in range(2):
        x = y[i].astype(np.complex128)
        for _ in range(6):
            x = project(x, (1, 48), 3)
        assert rel(r.outputs["signal"][i].cpu(), t(x)) <= 2e-5
    assert r.status() == ["max_iter"] * 2


@pytest.mark.parametrize("device", DEVICES)
def test_hsvd_recovers_planted_components(device):
    y, (f, lw, a) = fid()
    batch = np.stack([y, 3 * y])[:, None, None]
    r = solvers.solve("hsvd", t(batch).to(device), rank=3, dt=5e-4)
    out = {k: v.cpu().double().numpy() for k, v in r.outputs.items() if k != "signal"}
    for i, scale in enumerate((1, 3)):
        assert np.allclose(out["frequencies_hz"][i], f, atol=0.02)
        assert np.allclose(out["linewidths_hz"][i], lw, atol=0.05)
        assert np.allclose(out["amplitudes"][i], scale * np.abs(a), rtol=1e-3)
        assert np.allclose(out["phases_rad"][i], np.angle(a), atol=2e-3)
    assert rel(r.outputs["signal"].cpu(), t(batch)) == 0


@pytest.mark.parametrize("device", DEVICES)
def test_hlsvd_matches_the_numpy_fit_and_removes_the_band(device):
    y = fid(noise=0.02, seed=3)[0].astype(np.complex64)
    r = solvers.solve(
        "hsvd", t(y[None, None]).to(device), rank=3, dt=5e-4, remove_low=0.0, remove_high=80.0
    )
    wide = y.astype(np.complex128)
    h = np.lib.stride_tricks.sliding_window_view(wide, 48)
    v = np.linalg.svd(h, full_matrices=False)[2][:3].T
    z = np.linalg.eigvals(np.linalg.lstsq(v[:-1], v[1:], rcond=None)[0])
    z = z[np.argsort(np.angle(z))]
    basis = z[None] ** np.arange(len(y))[:, None]
    c = np.linalg.lstsq(basis, wide, rcond=None)[0]
    f = np.angle(z) / (2 * np.pi * 5e-4)
    assert np.allclose(r.outputs["frequencies_hz"].cpu().numpy(), f, atol=0.05)
    assert np.allclose(r.outputs["amplitudes"].cpu().numpy(), np.abs(c), rtol=2e-3)
    band = (f >= 0) & (f <= 80)
    assert band.sum() == 1
    assert rel(r.outputs["signal"][0, 0].cpu(), t(wide - basis[:, band] @ c[band])) <= 1e-3


def series(e=12, h=15, w=10, rank=3, sigma=0.05, seed=0):
    maps = cnoise((rank, h, w), seed) * 3
    curves = cnoise((e, rank), seed + 1)
    clean = np.einsum("er,rhw->ehw", curves, maps)
    return (clean + sigma * cnoise(clean.shape, seed + 2)).astype(np.complex64), clean


def mp_patch(m):
    """Veraart's rule on ``(E, pixels)``: the denoised patch, sigma and rank."""
    e, n = m.shape
    r, q = min(e, n), max(e, n)
    u, s, vh = np.linalg.svd(m, full_matrices=False)
    lam = np.sort(s**2 / q)
    cut, sigma2 = 0, 0.0
    for p in range(r):
        mean = lam[: p + 1].mean()
        if (lam[p] - lam[0]) / (4 * np.sqrt((p + 1) / q)) <= mean:
            cut, sigma2 = p + 1, mean
    s = s * (np.arange(r) < r - cut)
    return (u * s) @ vh, np.sqrt(sigma2), r - cut


def starts(n, block):
    """Full blocks only: where a remainder is left the last block moves inward."""
    block = min(block, n)
    return [*range(0, n - block + 1, block), *([n - block] if n % block else [])]


def mppca(y, block, shifts):
    """``shifts`` are offsets of the tiling; more images than a patch's pixels are allowed."""
    e, h, w = y.shape
    out = np.zeros(y.shape, np.complex128)
    sigma, rank, held = (np.zeros((h, w)) for _ in range(3))
    for sh, sw in shifts:
        for i in starts(h, block):
            for j in starts(w, block):
                rows = (sh + np.arange(i, i + min(block, h))) % h
                cols = (sw + np.arange(j, j + min(block, w))) % w
                at = np.ix_(rows, cols)
                patch = y[(slice(None), *at)]
                m, s, k = mp_patch(patch.reshape(e, -1).astype(np.complex128))
                out[(slice(None), *at)] += m.reshape(patch.shape)
                sigma[at] += s
                rank[at] += k
                held[at] += 1
    return out / held, sigma / held, rank / held


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["all", "none"])
def test_mppca_matches_the_numpy_patches(device, mode):
    y = np.stack([series(seed=1)[0], 1e-6 * series(seed=7)[0]])
    r = solvers.solve("mppca", t(y).to(device), block=4, shifts=mode)
    shifts = [(a, b) for a in range(4) for b in range(4)] if mode == "all" else [(0, 0)]
    for i in range(2):
        x, sigma, rank = mppca(y[i], 4, shifts)
        assert rel(r.outputs["image"][i].cpu(), t(x)) <= 2e-5
        assert np.allclose(r.outputs["sigma"][i].cpu().numpy(), sigma, rtol=1e-4)
        assert np.allclose(r.outputs["rank"][i].cpu().numpy(), rank, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("e", [64, 100])
def test_mppca_takes_series_longer_than_a_patch(device, e):
    y = series(e=e, h=10, w=10, rank=3, seed=2)[0]
    r = solvers.solve("mppca", t(y).to(device), stride=2)
    x, sigma, rank = mppca(y, 5, [(a, b) for a in (0, 2, 4) for b in (0, 2, 4)])
    assert rel(r.outputs["image"].cpu(), t(x)) <= 2e-5
    assert np.allclose(r.outputs["sigma"].cpu().numpy(), sigma, rtol=1e-4)
    assert np.allclose(r.outputs["rank"].cpu().numpy(), rank, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_mppca_finds_the_noise_level_and_the_rank(device):
    y, clean = series(e=30, h=40, w=40, rank=3, sigma=0.5, seed=4)
    r = solvers.solve("mppca", t(y).to(device), block=8, shifts="none")
    assert abs(r.outputs["sigma"].median().item() / 0.5 - 1) <= 0.1
    assert r.outputs["rank"].median().item() == 3
    assert rel(r.outputs["image"].cpu(), t(clean)) <= 0.5 * rel(t(y), t(clean))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["all", "none"])
@pytest.mark.parametrize("side", [11, 12])
def test_mppca_keeps_a_noiseless_series_whose_side_leaves_a_remainder(device, mode, side):
    y = series(e=8, h=side, w=side, rank=1, sigma=0.0, seed=3)[0]
    r = solvers.solve("mppca", t(y).to(device), shifts=mode)
    off = (r.outputs["image"].cpu() - t(y)).abs().amax() / t(y).abs().amax()
    assert off <= 1e-5 and r.outputs["sigma"].abs().amax() <= 1e-3 * t(y).abs().amax()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["all", "none"])
@pytest.mark.parametrize("side", [41, 42])
def test_mppca_finds_the_noise_in_every_pixel_of_a_side_with_a_remainder(device, mode, side):
    y = series(e=30, h=side, w=side, rank=3, sigma=0.5, seed=4)[0]
    r = solvers.solve("mppca", t(y).to(device), shifts=mode)
    sigma = r.outputs["sigma"].cpu() / 0.5
    assert sigma.min() >= 0.7 and sigma.max() <= 1.3 and abs(sigma.median() - 1) <= 0.1


def test_mppca_refuses_a_plane_of_one_pixel():
    with pytest.raises(ValueError, match="mppca: a 1 x 1 plane"):
        solvers.solve("mppca", torch.ones(8, 1, 1, dtype=torch.complex64))


def coils_kspace(coils=4, h=20, w=16, seed=0):
    r, c = np.linspace(-1, 1, h)[:, None], np.linspace(-1, 1, w)[None, :]
    disc = ((r**2 + c**2) < 0.6) * np.exp(0.6j * r)
    angle = 2 * np.pi * np.arange(coils) / coils
    maps = np.stack(
        [np.exp(-((r - np.cos(a)) ** 2 + (c - np.sin(a)) ** 2) / 3 + 0.5j * a * r) for a in angle]
    )
    k = fft2c(torch.from_numpy(maps * disc)).numpy()
    return k + 1e-3 * np.abs(k).max() * cnoise(k.shape, seed), maps


@pytest.mark.parametrize("device", DEVICES)
def test_loraks_leaves_out_of_smooth_phase_data_what_the_real_s_matrix_does(device):
    """Fully sampled data: the share of energy outside the rank, from the definition."""
    y = smooth_phase().astype(np.complex64)
    r = solvers.solve(
        "loraks",
        t(y[None]).to(device),
        mask=torch.ones(25, 25, device=device),
        rank=50,
        kernel=5,
        max_iter=1,
    )
    sv = np.linalg.svd(real_s(y.astype(np.complex128), 5)[0], compute_uv=False)
    # Each singular value of the complex form appears once per real dimension.
    want = float((sv[50:] ** 2).sum() / (sv**2).sum())
    got = float(r.info["tail_energy"].flatten()[0])
    print(f"loraks tail: {got:.3e}, from the definition {want:.3e}")
    assert abs(got - want) <= 0.02 * want


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("eigen", ["auto", "full"])
def test_loraks_matches_the_real_s_matrix(device, eigen):
    # Odd sides: every window has its mirrored partner, so the two forms are one.
    # The coil phase puts the peak one row below the grid centre: rolled back onto it.
    y = np.stack([coils_kspace(3, 21, 17, seed=s)[0] for s in (1, 2)]).astype(np.complex64)
    y = np.roll(y, -1, axis=-2)
    mask = line_mask(17, 2, 4, seed=2).expand(21, 17)
    r = solvers.solve(
        "loraks", t(y).to(device), mask=mask.to(device), rank=20, kernel=3, max_iter=8, eigen=eigen
    )
    m = mask.numpy().astype(np.float64)
    for i in range(2):
        data = y[i].astype(np.complex128) * m
        x = data
        for _ in range(8):
            x = loraks_step(x, (3, 3), 20)
            x = data + (1 - m) * x
        assert rel(r.outputs["kspace"][i].cpu(), t(x)) <= 3e-5
    assert r.status() == ["max_iter"] * 2
    assert r.info["mirror_centre_row"].flatten().tolist() == [10.0, 10.0]


def blocks_svt(x, block, thr):
    out = x.copy()
    e, h, w = x.shape
    for i in range(0, h, block):
        for j in range(0, w, block):
            patch = x[:, i : i + block, j : j + block]
            u, s, vh = np.linalg.svd(patch.reshape(e, -1), full_matrices=False)
            low = (u * np.maximum(s - thr, 0)) @ vh
            out[:, i : i + block, j : j + block] = low.reshape(patch.shape)
    return out


def c2(x, inverse=False):
    return fft2c(torch.from_numpy(x), inverse).numpy().astype(np.complex128)


@pytest.mark.parametrize("device", DEVICES)
def test_clear_matches_the_numpy_fista(device):
    y = coils_kspace(4, seed=3)[0].astype(np.complex64)
    mask = line_mask(16, 2, 4, seed=1).expand(20, 16)
    r = solvers.solve(
        "clear",
        t(y).to(device),
        mask=mask.to(device),
        lam=0.02,
        block=4,
        shift="fixed",
        tol=0.0,
        max_iter=60,
    )
    m = mask.numpy().astype(np.float64)
    b = c2(m * y, inverse=True)
    lam = 0.02 * np.abs(b).max()
    x, z, k = b, b, 1.0
    for _ in range(60):
        new = blocks_svt(z - c2(m * m * c2(z), inverse=True) + b, 4, lam)
        nk = (1 + np.sqrt(1 + 4 * k * k)) / 2
        x, z, k = new, new + (k - 1) / nk * (new - x), nk
    assert rel(r.outputs["coil_images"].cpu(), t(x)) <= 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_mussels_matches_the_numpy_iteration(device):
    k, maps = coils_kspace(3, seed=5)
    maps = maps / np.sqrt((np.abs(maps) ** 2).sum(0))
    image = c2(k, inverse=True)
    image = (image * maps.conj()).sum(0)
    r_ = np.linspace(-1, 1, 20)[:, None] * np.ones(16)
    shots = np.stack([image, image * np.exp(1.2j * r_)])
    masks = np.zeros((2, 20, 16))
    masks[0, 0::2], masks[1, 1::2] = 1, 1
    y = np.stack([m * c2(maps * s) for m, s in zip(masks, shots, strict=True)])
    y = y.astype(np.complex64)
    r = solvers.solve(
        "mussels",
        t(y).to(device),
        mask=torch.from_numpy(masks).float().to(device),
        maps=t(maps).to(device),
        rank=8,
        kernel=3,
        max_iter=10,
        lipschitz=1.01,
    )
    step = 1 / 1.01
    wide = maps.astype(np.complex64).astype(np.complex128)

    def adjoint(d):
        return np.stack(
            [
                (c2(m * d_s, inverse=True) * wide.conj()).sum(0)
                for m, d_s in zip(masks, d, strict=True)
            ]
        )

    b = adjoint(y.astype(np.complex128))
    x = step * b
    for _ in range(10):
        forward = np.stack([m * c2(wide * s) for m, s in zip(masks, x, strict=True)])
        v = x - step * (adjoint(forward) - b)
        x = c2(project(c2(v), (3, 3), 8), inverse=True)
    assert rel(r.outputs["image"].cpu(), t(x)) <= 3e-5
    assert r.info["iterations"].item() == 10
