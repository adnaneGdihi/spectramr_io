"""Synthetic diffusion series with known answers."""

import numpy as np
import torch
from spectramr_io.diffusion.sphere import hemisphere

DEVICES = ["cpu", "cuda"]


def device(name):
    import pytest

    if name == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    return torch.device(name)


def table(shells=(1000.0, 2000.0), directions=30, b0=2):
    b = [0.0] * b0
    g = [[0.0, 0.0, 0.0]] * b0
    for shell in shells:
        b += [shell] * directions
        g += hemisphere(directions).tolist()
    return np.array(b), np.array(g)


def rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    q *= np.sign(np.diag(r))
    q[:, 0] *= np.sign(np.linalg.det(q))
    return q


def compartments(b, g, fractions, tensors, s0=1000.0):
    """A mixture of Gaussian compartments: ``s0 sum_k f_k exp(-b g' D_k g)``."""
    return s0 * sum(
        f * np.exp(-b * np.einsum("ei,ij,ej->e", g, d, g))
        for f, d in zip(fractions, tensors, strict=True)
    )
