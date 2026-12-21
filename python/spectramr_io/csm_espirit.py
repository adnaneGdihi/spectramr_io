"""Soft-weighted ESPIRiT maps: ``coil_sensitivity.estimate_csm_espirit`` of the owner.

``espirit_maps(kspace, ...)`` returns what the owner returns for complex64 ``(B, C, H, W)``
k-space: the leading eigenvector of each pixel times ``clamp((lambda - t) / (1 - t), 0, 1)``, the
reference coil's phase removed, **not** normalised to unit coil RSS
(``estimate_smaps_calibrated(method="espirit")`` is the normalised form). With
``return_subspace=True`` it returns :class:`ESPIRiTSubspace`; the maps are the same either way.

The tensor's device picks the backend through the ``coils:espirit`` row of
``coverage.TENSOR_OPS``. Nothing is differentiated (a tensor that requires grad raises), and a
CUDA tensor never falls back to the host. On CUDA the data checks (a non-finite calibration
matrix, an eigensolver that did not converge) are read by ``gpu.check()``, since raising here
would wait for the GPU. ``provenance`` receives the backend and the options.
"""

from __future__ import annotations

import math
import operator
from collections.abc import MutableMapping
from dataclasses import asdict, dataclass
from typing import Any, NamedTuple

from spectramr_io import dispatch

__all__ = ["ESPIRiTSubspace", "espirit_maps"]

ESPIRIT = "coils:espirit"


class ESPIRiTSubspace(NamedTuple):
    """The owner's ``ESPIRiTSubspace``: ``maps`` ``(B, C, H, W)``, ``null_projector``
    ``(B, H, W, C, C)`` ``I - V V^H`` over the eigenvectors at or above ``eigen_threshold``, and
    the leading and second eigenvalues ``(B, H, W)``."""

    maps: Any
    null_projector: Any
    leading_eigenvalue: Any
    second_eigenvalue: Any


@dataclass(frozen=True)
class _Raw:
    acs_size: tuple[int, int]
    kernel_size: int
    sigma_threshold: float
    eigen_threshold: float
    phase_ref_coil: int
    max_n_keep: int | None
    return_subspace: bool
    threads: int | None


def espirit_maps(
    kspace: Any,
    *,
    kernel_size: int = 6,
    acs_size: int | tuple[int, int] = 24,
    sigma_threshold: float = 0.02,
    eigen_threshold: float = 0.95,
    phase_ref_coil: int = 0,
    max_n_keep: int | None = None,
    return_subspace: bool = False,
    threads: int | None = None,
    provenance: MutableMapping[str, Any] | None = None,
) -> Any:
    """The maps (or :class:`ESPIRiTSubspace`) of ``kspace`` on its device; see the module."""
    import torch

    if not isinstance(kspace, torch.Tensor):
        raise TypeError(f"{ESPIRIT}: expected a tensor, got {type(kspace).__name__}")
    if kspace.dim() != 4:
        raise ValueError(f"Expected 4D kspace (B, C, H, W), got {kspace.dim()}D")
    if kspace.dtype != torch.complex64:
        raise TypeError(f"{ESPIRIT}: kspace must be complex64, got {kspace.dtype}")
    coils = kspace.shape[1]
    acs = acs_size if isinstance(acs_size, tuple | list) else (acs_size, acs_size)
    if len(acs) != 2:
        raise ValueError(f"acs_size must be an int or (rows, cols), got {acs_size!r}")
    req = _Raw(
        (operator.index(acs[0]), operator.index(acs[1])),
        operator.index(kernel_size),
        float(sigma_threshold),
        float(eigen_threshold),
        operator.index(phase_ref_coil),
        None if max_n_keep is None else operator.index(max_n_keep),
        bool(return_subspace),
        threads,
    )
    if min(req.acs_size) < 1 or req.kernel_size < 1:
        raise ValueError(
            f"acs_size and kernel_size must be positive, got {acs_size}, {kernel_size}"
        )
    if not (math.isfinite(req.sigma_threshold) and req.sigma_threshold >= 0):
        raise ValueError(f"sigma_threshold must be >= 0, got {sigma_threshold}")
    if not req.eigen_threshold < 1:
        raise ValueError(f"eigen_threshold must be < 1, got {eigen_threshold}")
    if not 0 <= req.phase_ref_coil < coils:
        raise ValueError(f"phase_ref_coil must be in [0, {coils}), got {phase_ref_coil}")
    if req.max_n_keep is not None and req.max_n_keep < 0:
        raise ValueError(f"max_n_keep must be >= 0 or None, got {max_n_keep}")
    if req.return_subspace and coils < 2:
        raise ValueError(f"return_subspace needs two coils or more, got {coils}")
    made = dispatch.op(ESPIRIT, kspace, req=req, provenance=provenance)
    if provenance is not None:
        provenance.setdefault("options", {})[ESPIRIT] = asdict(req)
    return made
