"""What the tests of the k-space methods share: noisy small problems and ridge fits in float64
NumPy, written from the methods' definitions and apart from the solver."""

import numpy as np
import torch
from _solver_problems import synthetic
from spectramr_io import gpu

CUDA = torch.cuda.is_available() and gpu.available()


def noisy(items=1, coils=4, h=32, w=24, noise=0.01, seed=0):
    """``(kspace, maps)`` of blobs with noise of ``noise`` times the k-space peak."""
    k, maps = synthetic(items=items, coils=coils, h=h, w=w, seed=seed)
    g = torch.Generator().manual_seed(seed + 100)
    return k + noise * k.abs().max() * torch.randn(k.shape, dtype=k.dtype, generator=g), maps


def ridge(a, t, lam):
    """``argmin ||a w - t||^2 + lam ||a^H a||_F / n ||w||^2`` by a stacked QR least squares."""
    n = a.shape[1]
    t = t.reshape(len(t), -1)
    load = np.sqrt(lam * np.linalg.norm(a.conj().T @ a) / n)
    lhs = np.concatenate([a, load * np.eye(n)])
    return np.linalg.lstsq(lhs, np.concatenate([t, np.zeros((n, t.shape[1]))]), rcond=None)[0]


def wide(x):
    return x.numpy().astype(np.complex128)


def error(got, want):
    """``max |got - want| / max |want|``."""
    return float(np.abs(got - want).max() / np.abs(want).max())


def ifft2c(x):
    x = np.fft.ifftshift(x, axes=(-2, -1))
    return np.fft.fftshift(np.fft.ifft2(x, norm="ortho"), axes=(-2, -1))
