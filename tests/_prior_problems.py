"""Problems and float64 references of the image-prior and graph methods' tests."""

import numpy as np
import torch
from _dynamic_problems import dft2
from _series_problems import cartesian_system
from _solver_problems import synthetic

H, W = 16, 16


def problem(items=1, h=H, w=W, noise=0.01, seed=0, keep=0.55):
    """``(kspace, mask, maps, truth)``: a real, non-negative image inside a disc, sampled at random
    points with a full centre."""
    maps = synthetic(items=1, coils=4, h=h, w=w)[1]
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    truth = (x**2 + y**2 < 0.7).double() + 0.7 * ((x - 0.2) ** 2 + y**2 < 0.1)
    g = torch.Generator().manual_seed(seed)
    mask = (torch.rand(h, w, generator=g) < keep).float()
    mask[h // 2 - 2 : h // 2 + 2, w // 2 - 2 : w // 2 + 2] = 1
    k = dft2(maps.to(torch.complex128) * truth).expand(items, -1, -1, -1)
    k = k + noise * torch.randn(k.shape, dtype=k.dtype, generator=g)
    return (k * mask).to(torch.complex64), mask, maps, truth


def system(k, mask, maps):
    """``(A, y)`` of the first item in complex128."""
    return cartesian_system(mask[None], maps), k[0].numpy().astype(np.complex128).ravel()


def haar(n, levels=1):
    """The orthonormal Haar analysis matrix along one axis of an ``(n, n)`` image, level by level on
    the low band of both axes: the matrix on the flattened image."""
    whole = np.eye(n * n)
    for lv in range(levels):
        m = n >> lv
        low = np.zeros((m, m))
        i = np.arange(m // 2)
        low[i, 2 * i] = low[i, 2 * i + 1] = low[m // 2 + i, 2 * i] = 0.5**0.5
        low[m // 2 + i, 2 * i + 1] = -(0.5**0.5)
        band = np.zeros((n * n, n * n))
        at = (np.arange(m)[:, None] * n + np.arange(m)).ravel()
        rest = np.setdiff1d(np.arange(n * n), at)
        band[np.ix_(at, at)] = np.kron(low, low)
        band[rest, rest] = 1
        whole = band @ whole
    return whole


def details(n, levels=1):
    """1 where a coefficient of :func:`haar` is a detail."""
    d = np.ones((n, n))
    d[: n >> levels, : n >> levels] = 0
    return d.ravel()


def fista(a, y, prox, iterations=6000, x=None):
    """``argmin 1/2 ||A x - y||^2 + R(x)`` with ``prox(v, step)``, restarted, in complex128."""
    gram, b = a.conj().T @ a, a.conj().T @ y
    step = 1 / np.linalg.eigvalsh(gram)[-1]
    x = np.zeros_like(b) if x is None else x
    z, t = x, 1.0
    for _ in range(iterations):
        new = prox(z - step * (gram @ z - b), step)
        if np.vdot(z - new, new - x).real > 0:
            t = 1.0
        after = (1 + (1 + 4 * t * t) ** 0.5) / 2
        z = new + (t - 1) / after * (new - x)
        x, t = new, after
    return x


def iht_steps(a, y, lam, size, basis, steps):
    """``(x, margin)`` of ``steps`` hard-thresholded gradient steps of length ``size`` from ``A^H y``,
    ``basis`` ``(Psi, details)``: ``margin`` is the smallest ``||c| / t - 1|`` a detail had."""
    gram, b = a.conj().T @ a, a.conj().T @ y
    (psi, d), x, margin = basis, b, np.inf
    for _ in range(steps):
        c = psi @ (x - size * (gram @ x - b))
        margin = min(margin, np.abs(np.abs(c[d > 0]) / (size * lam) - 1).min())
        x = psi.T @ np.where((np.abs(c) > size * lam) | (d == 0), c, 0)
    return x, margin


def soft(v, t):
    return v * np.maximum(1 - t / np.maximum(np.abs(v), 1e-300), 0)


def flat(image):
    return image.cpu().numpy().astype(np.complex128).ravel()


def off(got, want):
    return np.linalg.norm(got - want) / np.linalg.norm(want)
