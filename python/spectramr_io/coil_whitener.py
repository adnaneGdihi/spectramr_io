"""The ZCA whitener of a coil noise covariance, its inverse and its condition number."""

from __future__ import annotations

import torch

from spectramr_io.dispatch import exact_products
from spectramr_io.hermitian import eigh


def _eigh(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Ours has no gradient. Only V f(w) V^H and w are read, so the phase convention is free.
    if torch.is_grad_enabled() and matrix.requires_grad:
        return torch.linalg.eigh(matrix)
    return eigh(matrix.detach())


def zca_whitener(
    cov: torch.Tensor, *, max_condition: float = 1e6
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(Sigma^{-1/2}, Sigma^{1/2})`` of a Hermitian positive-definite ``[C, C]`` covariance.

    Computed once in complex128 from ``eigh`` and returned as complex64. Not for a
    per-step path: the condition check reads the eigenvalues on the host.

    Raises:
        ValueError: on a non-square or non-Hermitian matrix, a non-positive eigenvalue,
            or a condition number above ``max_condition``.
    """
    if cov.dim() != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"cov must be a square [C, C] matrix, got shape {tuple(cov.shape)}.")
    sigma = cov.to(torch.complex128)
    # Gross asymmetry only: a fitted matrix is Hermitian to its input precision, then symmetrised.
    tol = 100.0 * torch.finfo(cov.real.dtype if cov.is_complex() else cov.dtype).eps
    if float((sigma - sigma.conj().T).abs().max()) > tol * float(sigma.abs().max()):
        raise ValueError(
            "cov is not Hermitian; a noise covariance must equal its conjugate transpose."
        )
    evals, evecs = _eigh(0.5 * (sigma + sigma.conj().T))
    low, high = float(evals[0]), float(evals[-1])
    if low <= 0.0:
        raise ValueError(f"cov is not positive definite: smallest eigenvalue {low:.3e}.")
    condition = high / low
    if condition > max_condition:
        raise ValueError(
            f"cov has condition number {condition:.3e} > max_condition={max_condition:.1e}; "
            "whitening would amplify the weakest eigen-channel's noise without bound."
        )
    root = evals.sqrt().to(evecs.dtype)
    with exact_products(evecs):
        whiten = (evecs / root) @ evecs.conj().T
        unwhiten = (evecs * root) @ evecs.conj().T
    return whiten.to(torch.complex64), unwhiten.to(torch.complex64)


class _Basis:
    """One ``Sigma``'s whitener, unwhitener and condition number, computed once.

    With a kept-coil mask ``keep`` the pair is ``Sigma_KK^{-1/2}`` and ``Sigma_KK^{1/2}``
    of the kept block, embedded at full size with zero rows and columns for dropped coils.
    """

    def __init__(self, cov: torch.Tensor, keep: torch.Tensor | None = None) -> None:
        self.coils = int(cov.shape[-1])
        index = None if keep is None or bool(keep.all()) else keep.nonzero().flatten()
        block = cov if index is None else cov[index][:, index]
        # The dtype it was fitted in: zca_whitener's Hermitian tolerance is that dtype's eps.
        whiten, unwhiten = zca_whitener(block)
        evals = _eigh(block.to(torch.complex128))[0]
        self.condition = float(evals[-1] / evals[0])
        self.kept = self.coils if index is None else int(index.numel())
        if index is None:
            self.whiten, self.unwhiten = whiten, unwhiten
        else:
            self.whiten = _embedded(whiten, index, self.coils)
            self.unwhiten = _embedded(unwhiten, index, self.coils)
        self.keep = None if index is None else keep.clone()

    def noise_covariance(self, dtype: torch.dtype) -> torch.Tensor:
        """The whitened ``noise_covariance``: identity on the kept coils, zero elsewhere."""
        eye = torch.eye(self.coils, dtype=dtype)
        return eye if self.keep is None else eye * self.keep.to(eye.real.dtype)


def _embedded(block: torch.Tensor, index: torch.Tensor, coils: int) -> torch.Tensor:
    full = torch.zeros(coils, coils, dtype=block.dtype)
    full[index[:, None], index[None, :]] = block
    return full
