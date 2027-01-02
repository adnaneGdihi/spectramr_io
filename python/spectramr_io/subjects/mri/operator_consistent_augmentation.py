"""``OperatorConsistentAugmentation`` (Rust ``transforms::project::operator_consistent``)."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Any

import torch

from spectramr_io.subjects.mri.keys import NON_COIL_KEYS
from spectramr_io.subjects.mri.pe_axis import check_pe_axis
from spectramr_io.subjects.transform import NativeStage, Transform

__all__ = ["GridGroup", "OperatorConsistentAugmentation", "coil_noise_factor"]


class GridGroup(StrEnum):
    """Grid-exact image-space group elements; a continuous rotation is not a member."""

    FLIP_PE = "flip_pe"
    FLIP_RO = "flip_ro"
    ROT90 = "rot90"
    SHIFT = "shift"


def coil_noise_factor(cov: torch.Tensor, *, trace_normalised: bool = False) -> torch.Tensor:
    """Lower Cholesky factor of ``cov`` in complex128; with ``trace_normalised`` of ``cov * C / tr(cov)``."""
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"covariance must be a square matrix, got shape {tuple(cov.shape)}.")
    sigma = cov.to(torch.complex128)
    if trace_normalised:
        sigma = sigma * (sigma.shape[0] / sigma.diagonal().real.sum())
    factor, info = torch.linalg.cholesky_ex(sigma)
    if int(info) != 0:
        raise ValueError(
            f"covariance is not positive definite (Cholesky failed at order {int(info)})."
        )
    return factor


class OperatorConsistentAugmentation(NativeStage, Transform):
    """Move the image by a grid element and measure it again: ``x = S^H F^H k`` is flipped, turned or
    shifted, the same coil maps and mask are applied, and coil noise is added.

    ``groups`` are the elements one is drawn from per sample. ``noise_covariance`` is the complex
    ``(C, C)`` covariance of the coils; only its shape counts, since ``sigma`` sets the level (the root
    of the coil-averaged ``E|n|^2``, in units of the k-space). ``pe_axis`` is ``"W"`` or ``"H"``.
    The subject needs its complex maps under ``sensitivity_complex``.
    """

    _plane_stage = "OperatorConsistentAugmentation"
    _non_coil_keys = NON_COIL_KEYS
    #: What :meth:`applied_record` calls the covariance.
    _covariance_name = "custom"
    #: When a training run applies it: validation stays on clean data.
    RANDOMNESS = "train_only"

    def __init__(
        self,
        groups: Sequence[GridGroup | str],
        noise_covariance: torch.Tensor,
        sigma: float | None = None,
        *,
        pe_axis: str,
        kspace_keys: Sequence[str] = ("kspace",),
        source_key: str | None = None,
        max_shift: int = 4,
        run_seed: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not groups:
            raise ValueError("groups must name at least one grid element.")
        if sigma is None or sigma <= 0.0:
            raise ValueError(f"sigma is required and must be > 0 (raw k-space units), got {sigma}.")
        self.groups = tuple(GridGroup(g) for g in groups)
        if max_shift < (1 if GridGroup.SHIFT in self.groups else 0):
            raise ValueError(f"max_shift must be >= 1 when 'shift' is a group, got {max_shift}.")
        self.kspace_keys = tuple(kspace_keys)
        self.source_key = source_key
        if source_key is None and self.kspace_keys:
            self.source_key = self.kspace_keys[0]
        if self.source_key not in self.kspace_keys:
            raise ValueError(
                f"source_key {self.source_key!r} must be one of kspace_keys {self.kspace_keys}."
            )
        self.pe_axis = check_pe_axis(pe_axis)
        cov = torch.as_tensor(noise_covariance)
        if not cov.is_complex():
            raise TypeError(
                "noise_covariance must be complex: a real matrix drops the phase of the coupling "
                "between the coils."
            )
        self._noise_chol = coil_noise_factor(cov)
        self.sigma = float(sigma)
        self._noise_scale = self.sigma / float(torch.diagonal(cov).real.mean()) ** 0.5
        self.max_shift = int(max_shift)
        self.run_seed = run_seed

    def _plane_options(self) -> dict[str, object]:
        chol = torch.view_as_real(self._noise_chol.resolve_conj())
        return {
            "groups": [g.value for g in self.groups],
            "sigma": self.sigma,
            "max_shift": self.max_shift,
            "pe_axis": self.pe_axis,
            "kspace_keys": list(self.kspace_keys),
            "source_key": self.source_key,
            "run_seed": self.run_seed,
            "chol": chol.contiguous().numpy(),
            "noise_scale": self._noise_scale,
            "non_coil": list(self._non_coil_keys),
        }

    def applied_record(self) -> dict[str, object]:
        """The declaration, for the provenance of a sample."""
        return {
            "groups": [g.value for g in self.groups],
            "sigma": self.sigma,
            "max_shift": self.max_shift,
            "pe_axis": self.pe_axis,
            "kspace_keys": list(self.kspace_keys),
            "source_key": self.source_key,
            "noise_covariance": self._covariance_name,
            "randomness": self.RANDOMNESS,
            "run_seed": self.run_seed,
        }
