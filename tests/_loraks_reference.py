"""Haldar's real LORAKS ``S`` matrix from its definition, and smooth-phase data for it."""

import numpy as np
import torch
from _solver_problems import fft2c


def real_s(x, size):
    """Haldar's real ``S`` matrix (2014) element by element, ``k`` and ``p`` counted from the
    centre: ``A = f(k - p)``, ``B = f(-k - p)``, ``k`` every centre whose ``A`` window is inside the
    plane, ``p`` an odd square window. Returns ``S`` and the sample each entry of ``A``, ``B`` holds."""
    c, h, w = x.shape
    half = size // 2
    p = [
        (ch, a, b)
        for ch in range(c)
        for a in range(-half, half + 1)
        for b in range(-half, half + 1)
    ]
    rows = [(r, q) for r in range(half, h - half) for q in range(half, w - half)]
    at_a = [[(ch, r - a, q - b) for ch, a, b in p] for r, q in rows]
    at_b = [
        [(ch, (2 * (h // 2) - r - a) % h, (2 * (w // 2) - q - b) % w) for ch, a, b in p]
        for r, q in rows
    ]
    at_a, at_b = (tuple(np.moveaxis(np.array(at), -1, 0)) for at in (at_a, at_b))
    f, g = x[at_a], x[at_b]
    s = np.block([[f.real - g.real, g.imag - f.imag], [f.imag + g.imag, f.real + g.real]])
    return s, at_a, at_b


def smooth_phase(n=25, coils=3):
    """Coil k-space of blobs under smooth coil phases, ``(coils, n, n)``."""
    y, x = np.meshgrid(*[np.linspace(-1, 1, n)] * 2, indexing="ij")

    def blob(a, b, s):
        return np.exp(-((x - a) ** 2 + (y - b) ** 2) / s)

    image = blob(0.2, -0.1, 0.1) + 0.6 * blob(-0.35, 0.3, 0.03) + 0.4 * blob(0.3, 0.4, 0.02)
    maps = np.stack(
        [
            (1 + 0.5 * x * np.cos(a) + 0.5 * y * np.sin(a))
            * np.exp(1j * (a + 0.8 * x * np.sin(a) - 0.6 * y))
            for a in 2 * np.pi * np.arange(coils) / coils + 0.3
        ]
    )
    k = fft2c(torch.from_numpy(maps * image)).numpy()
    return k


def mean_over(shape, at, values):
    """The sum of ``values`` over the entries that hold each sample, and their number."""
    total = np.zeros(shape, values.dtype)
    count = np.zeros(shape)
    np.add.at(total, at, values)
    np.add.at(count, at, 1)
    return total, count


def truncate(m, rank):
    u, s, vh = np.linalg.svd(m, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vh[:rank]


def loraks_step(x, window, rank):
    """Rank projection of the real ``S`` matrix and its least-squares pseudo-inverse."""
    s, at_a, at_b = real_s(x, window[0])
    low = truncate(s, rank)
    top, bottom = np.split(low, 2, axis=0)
    (t11, t12), (t21, t22) = np.split(top, 2, axis=1), np.split(bottom, 2, axis=1)
    own, count = mean_over(x.shape, at_a, (t11 + t22) / 2 + 1j * (t21 - t12) / 2)
    other, held = mean_over(x.shape, at_b, (t22 - t11) / 2 + 1j * (t21 + t12) / 2)
    return (own + other) / (count + held)
