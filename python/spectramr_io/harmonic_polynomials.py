"""Harmonic homogeneous polynomials of three variables, as coefficients over the monomials."""

from __future__ import annotations

import torch


def monomial_exponents(degree: int) -> torch.Tensor:
    """Return the ``[n, 3]`` integer exponents of the monomials of total degree ``degree``."""
    if degree < 0:
        raise ValueError(f"degree must be non-negative, got {degree}")
    rows = [
        (a, b, degree - a - b) for a in range(degree, -1, -1) for b in range(degree - a, -1, -1)
    ]
    return torch.tensor(rows, dtype=torch.long)


def _laplacian_matrix(degree: int) -> torch.Tensor:
    """Matrix of the Laplacian from degree-``degree`` to degree-``degree-2`` monomials."""
    src, dst = monomial_exponents(degree), monomial_exponents(degree - 2)
    lap = torch.zeros(dst.shape[0], src.shape[0], dtype=torch.float64)
    for j, e in enumerate(src):
        for axis in range(3):
            if e[axis] >= 2:
                target = e.clone()
                target[axis] -= 2
                i = int(torch.nonzero((dst == target).all(dim=1))[0])
                lap[i, j] += float(e[axis] * (e[axis] - 1))
    return lap


def harmonic_coefficients(degree: int) -> torch.Tensor:
    """Coefficients ``[2l+1, n_mono]`` of a basis of harmonic homogeneous polynomials of degree ``l``."""
    if degree < 1:
        raise ValueError(f"degree must be >= 1, got {degree}")
    n_mono = monomial_exponents(degree).shape[0]
    if degree == 1:
        return torch.eye(n_mono, dtype=torch.float64)
    lap = _laplacian_matrix(degree)
    _, s, vh = torch.linalg.svd(lap, full_matrices=True)
    rank = int((s > 1e-10 * s.max()).sum())
    kernel = vh[rank:]
    if kernel.shape[0] != 2 * degree + 1:
        raise RuntimeError(f"harmonic space of degree {degree} has dimension {kernel.shape[0]}")
    return kernel
