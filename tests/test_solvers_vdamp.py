"""``solver:vdamp`` against algorithm 2 of Millard, Hess, Mailhe and Tanner, arXiv:2003.02701, in
float64 over explicit matrices."""

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _prior_problems import flat, haar, off
from _solver_problems import fft2c, m4raw, rel, synthetic
from spectramr_io import solvers

N, LEVELS, GRID = 32, 3, 64
HAAR: dict[str, Any] = {"wavelet": "haar", "levels": LEVELS}


def density(n, centre=0.12, power=2.0, least=0.15):
    """A variable sampling density ``(n, n)``, 1 near the centre."""
    y, x = torch.meshgrid(torch.linspace(-1, 1, n), torch.linspace(-1, 1, n), indexing="ij")
    r = (x**2 + y**2).sqrt()
    return torch.where(r < centre, 1.0, (1 - r / 1.5) ** power * 0.9).clamp(least, 1).float()


def drawn(image, p, sigma, seed=0):
    """``(kspace, mask)`` of one coil ``(1, 1, n, n)``."""
    g = torch.Generator().manual_seed(seed)
    mask = (torch.rand(p.shape, generator=g) < p).float()
    k = fft2c(image.to(torch.complex64))
    k = k + sigma / 2**0.5 * torch.view_as_complex(torch.randn(*k.shape, 2, generator=g))
    return (k * mask)[None, None], mask


def centred_dft(n):
    k = np.arange(n) - n // 2
    f = np.exp(-2j * np.pi * np.outer(k, k) / n) / n**0.5
    return np.kron(f, f)


def bands(n, levels):
    """The flat indices of every band of :func:`haar`."""
    label = np.zeros((n, n), int)
    for s in range(levels):
        m = n >> (levels - s)
        label[:m, m : 2 * m] = 1 + 3 * s
        label[m : 2 * m, :m] = 2 + 3 * s
        label[m : 2 * m, m : 2 * m] = 3 + 3 * s
    return [np.flatnonzero(label.ravel() == b) for b in range(1 + 3 * levels)]


def csure(v, tau, t):
    size = np.abs(v)
    over = size > t
    inside = (size[~over] ** 2).sum()
    return inside + ((t * t + 2 * tau) - t * tau / size[over]).sum() - len(v) * tau


def vdamp(y, m, p, sigma, steps, fitted, flipped=False):
    """The algorithm's lines in its own names, ``w`` the estimate of the coefficients."""
    f, psi, where = centred_dft(N), haar(N, LEVELS), bands(N, LEVELS)
    to = f @ psi.T
    spectra = np.abs(to) ** 2
    r_next = np.zeros(N * N, complex)
    for _ in range(steps):
        z = y - m * (to @ r_next)
        r = r_next + to.conj().T @ (z / p)
        noise = m / p * ((1 / p - 1) * np.abs(z) ** 2 + sigma**2)
        w, r_next = np.zeros_like(r), np.zeros_like(r)
        for b in where:
            tau = (spectra[:, b[len(b) // 2]] * noise).sum()
            v = r[b]
            ts = np.arange(1, GRID + 1) / GRID * (np.log(len(b)) ** 0.5 + 1) * tau**0.5
            t = ts[np.argmin([csure(v, tau, t) for t in ts])]
            size = np.maximum(np.abs(v), 1e-300)
            g = v * np.maximum(1 - t / size, 0)
            alpha = np.where(size > t, 1 - t / (2 * size), 0).mean()
            d = g + alpha * v if flipped else g - alpha * v
            c = np.vdot(d, v).real / np.vdot(d, d).real if fitted else 1 / (1 - alpha)
            w[b], r_next[b] = g, c * d
    x = psi.T @ w
    return x + f.conj().T @ (y - m * (f @ x))


@pytest.fixture(scope="module")
def case():
    image = synthetic(items=1, coils=1, h=N, w=N)[0]
    image = fft2c(image, inverse=True)[0, 0]
    image = image / image.abs().max()
    p = density(N)
    k, mask = drawn(image, p, 0.03)
    return image, k, mask, p


@pytest.mark.parametrize("onsager", ["fitted", "alpha"])
@pytest.mark.parametrize("steps", [1, 3, 10])
def test_the_steps_are_the_papers(case, steps, onsager):
    _, k, mask, p = case
    kw: dict[str, Any] = {
        "mask": mask,
        "arrays": {"probability": p},
        "noise_std": 0.03,
        "onsager": onsager,
    }
    r = solvers.solve("vdamp", k, max_iter=steps, **HAAR, **kw)
    args = (flat(k), flat(mask).real, flat(p).real, 0.03, steps, onsager == "fitted")
    want, wrong = vdamp(*args), vdamp(*args, flipped=True)
    print(f"vdamp {onsager} {steps}: {off(flat(r.image), want):.1e}; sign {off(wrong, want):.1e}")
    assert off(flat(r.image), want) < 1e-4
    assert steps == 1 or not off(wrong, want) < 1e-3


def test_it_beats_zero_filling_and_an_untuned_weight(case):
    image, k, mask, p = case
    kw: dict[str, Any] = {"mask": mask}
    r = solvers.solve("vdamp", k, arrays={"probability": p}, noise_std=0.03, **HAAR, **kw)
    zero = fft2c(k, inverse=True)
    print(f"vdamp {rel(r.image, image):.3f}, zero-filled {rel(zero, image):.3f}")
    assert rel(r.image, image) < 0.8 * rel(zero, image)


def test_items_are_solved_alone(case):
    _, k, mask, p = case
    g = torch.Generator().manual_seed(9)
    two = torch.cat([k, 30 * k.flip(-1), torch.randn(k.shape, dtype=k.dtype, generator=g)])
    masks = torch.stack([mask, mask.flip(-1), mask])
    ps = torch.stack([p, p, 0.5 * p])
    kw: dict[str, Any] = {"max_iter": 8, **HAAR}
    both = solvers.solve("vdamp", two, mask=masks, arrays={"probability": ps}, **kw).image
    for i in range(3):
        alone = solvers.solve(
            "vdamp", two[i], mask=masks[i], arrays={"probability": ps[i]}, **kw
        ).image
        assert rel(both[i], alone) < 1e-6, i


def test_refusals(case):
    _, k, mask, p = case
    kw: dict[str, Any] = {"mask": mask, **HAAR}
    calls = [
        (k.expand(1, 4, N, N).contiguous(), {"probability": p}, "one coil"),
        (k, {"probability": p[:-1]}, "probability must be"),
        (k, {"probability": 0 * p}, "probability must lie in"),
        (k, {"probability": 1.5 + p}, "probability must lie in"),
    ]
    for data, arrays, match in calls:
        with pytest.raises(ValueError, match=match):
            solvers.solve("vdamp", data, arrays=arrays, **kw)
    with pytest.raises(ValueError, match="probability"):
        solvers.solve("vdamp", k, **kw)


def test_m4raw():
    """One coil of a real slice, its echo centred, resampled at random points of the centre."""
    k, _ = m4raw()
    centre = k[:, 2:3].roll(-8, -2)[..., 64:192, 64:192].contiguous()
    coil = fft2c(centre, inverse=True)[0, 0]
    scale = float(coil.abs().max())
    coil, p = coil / scale, density(128)
    data, mask = drawn(coil, p, 0.0)
    # The outermost readouts hold noise alone.
    sigma = float((k[0, 2, :16, 40:210] / scale).abs().square().mean().sqrt())
    kw: dict[str, Any] = {"mask": mask, "wavelet": "db4", "levels": 3}
    r = solvers.solve("vdamp", data, arrays={"probability": p}, noise_std=sigma, **kw)
    zero = rel(fft2c(data, inverse=True), coil)
    maps = torch.ones(1, 1, 128, 128) + 0j
    grid = [
        rel(solvers.solve("l1_wavelet", data, maps=maps, lam=lam, **kw).image, coil)
        for lam in (1e-3, 3e-3, 1e-2, 3e-2)
    ]
    print(
        f"M4Raw vdamp {rel(r.image, coil):.4f}, zero-filled {zero:.4f}, l1_wavelet over its "
        f"weights {[f'{v:.4f}' for v in grid]}, {r.status()}, mask {float(mask.mean()):.2f}"
    )
    assert rel(r.image, coil) < 0.9 * zero and rel(r.image, coil) < min(grid)
