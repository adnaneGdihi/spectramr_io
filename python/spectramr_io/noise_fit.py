"""Self-calibrated coil noise covariance of one scan, on the tensor's device, and its store.

``fit_scan_covariance(kspace, support, support_policy=...)`` is
``scan_coil_calibration.fit_scan_covariance``: the ``(C, C)`` :math:`\\Sigma_n` of raw
``(S, C, H, W)`` (or ``(C, H, W)``) coil k-space with the phase-encode axis last, fitted from the
coil null space of ESPIRiT and divided by the fraction of phase-encode columns it was fitted on.

* The tensor's device picks the backend: a CPU tensor or numpy array runs the host code (complex64
  or complex128), a CUDA tensor runs the device code (complex64; complex128 raises). Neither falls
  back to the other. ``NoiseFit.backend`` stamps which ran.
* The CUDA path moves three small things through the host, each a documented step and not a
  fallback: the support mask, the ``S C 24 24`` ACS window (calibration eigh) and the ``C^4 + C^2``
  totals (the ``C^2 x C^2`` solve), the result going back to the device. It synchronises the stream.
* ``support`` is the 1-D bool mask of acquired phase-encode columns (``pe_support`` reads it off the
  data). ``support_policy`` is ``"band"`` (a gap raises :class:`NonBandSupportError`) or ``"acs"``
  (fit the central sampled run); anything else raises.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from spectramr_io import _native, op_entries
from spectramr_io.dispatch import resolved

__all__ = [
    "ACS_SIZE",
    "EIGEN_THRESHOLD",
    "KERNEL_SIZE",
    "NoiseFit",
    "NonBandSupportError",
    "UnidentifiableCovarianceError",
    "as_slice_batch",
    "fit_covariance",
    "fit_scan_covariance",
    "fit_scan_noise_covariance",
    "noise_power",
    "pe_support",
    "read_covariances",
    "sigma_fit_window",
    "write_covariances",
]

#: ``DEFAULT_CALIBRATION`` of ``scan_coil_calibration.py``, recorded in every store header.
ACS_SIZE, KERNEL_SIZE, EIGEN_THRESHOLD = 24, 6, 0.95
#: ``_SIGMA_FIT_SLICES`` of ``m4raw_dataset.py``: the central slices a group's fit reads.
SIGMA_FIT_SLICES = 2


class NonBandSupportError(ValueError):
    """The sampled phase-encode columns are not one contiguous band (or have no central run)."""


class UnidentifiableCovarianceError(RuntimeError):
    """The null spaces carry too little coil diversity to determine the covariance."""


@dataclass(frozen=True)
class NoiseFit:
    """A fitted :math:`\\Sigma_n` and what it was fitted on (for provenance)."""

    covariance: Any
    backend: str
    fit_fraction: float
    sampled_fraction: float
    restricted: bool
    condition: float


def _reraise(e: Exception) -> Exception:
    text = str(e)
    if isinstance(e, ValueError) and text.startswith("NonBandSupportError: "):
        return NonBandSupportError(text.removeprefix("NonBandSupportError: "))
    if isinstance(e, RuntimeError) and text.startswith("UnidentifiableCovarianceError: "):
        return UnidentifiableCovarianceError(text.removeprefix("UnidentifiableCovarianceError: "))
    return e


def as_slice_batch(kspace: Any) -> Any:
    """``(C, H, W)`` or ``(S, C, H, W)`` complex -> ``(S, C, H, W)``; anything else raises."""
    dtype = kspace.dtype
    if not (np.issubdtype(dtype, np.complexfloating) if isinstance(kspace, np.ndarray) else dtype.is_complex):
        raise TypeError(f"expected complex k-space, got {dtype}.")
    if kspace.ndim == 3:
        return kspace[None]
    if kspace.ndim == 4:
        return kspace
    raise ValueError(f"expected (C, H, W) or (S, C, H, W) coil k-space, got {tuple(kspace.shape)}.")


def pe_support(kspace: Any) -> Any:
    """1-D bool over the phase-encode (last) axis: the columns that carry any energy."""
    if kspace.ndim < 3:
        raise ValueError(
            f"[M4Raw] a split target needs at least (C, H, W) k-space, got {tuple(kspace.shape)}."
        )
    if isinstance(kspace, np.ndarray):
        support = np.abs(kspace).sum(axis=tuple(range(kspace.ndim - 1))) > 0
        any_sampled = bool(support.any())
    else:
        support = kspace.abs().sum(dim=tuple(range(kspace.ndim - 1))) > 0
        any_sampled = bool(support.any())
    if not any_sampled:
        raise ValueError(
            "[M4Raw] found no sampled phase-encode columns in this group (the whole k-space is "
            "zero). Splitting it would train on noise alone."
        )
    return support


def sigma_fit_window(num_slices: int, fit_slices: int = SIGMA_FIT_SLICES) -> range:
    """The central ``fit_slices`` of a ``num_slices`` volume the group fit reads."""
    lo = max(0, (int(num_slices) - fit_slices) // 2)
    return range(lo, min(int(num_slices), lo + fit_slices))


def _support_array(support: Any) -> np.ndarray:
    if isinstance(support, np.ndarray):
        out = support
    else:
        import torch

        if not isinstance(support, torch.Tensor):
            raise TypeError(f"support must be a bool array or tensor, got {type(support).__name__}")
        out = support.detach().cpu().numpy()
    if out.dtype != np.bool_ or out.ndim != 1:
        raise TypeError(f"support must be a 1-D bool mask, got {out.dtype} {out.shape}")
    return np.ascontiguousarray(out)


def _knobs(acs_size: int, kernel_size: int, eigen_threshold: float, sigma_threshold: float) -> dict:
    return {
        "acs_size": acs_size,
        "kernel_size": kernel_size,
        "eigen_threshold": eigen_threshold,
        "sigma_threshold": sigma_threshold,
    }


def _wrap(info: dict, cov: Any) -> NoiseFit:
    return NoiseFit(
        cov,
        info["backend"],
        info["fit_fraction"],
        info["sampled_fraction"],
        info["restricted"],
        info["condition"],
    )


def fit_covariance(
    kspace: Any,
    support: Any,
    *,
    support_policy: str = "band",
    acs_size: int = ACS_SIZE,
    kernel_size: int = KERNEL_SIZE,
    eigen_threshold: float = EIGEN_THRESHOLD,
    sigma_threshold: float = 0.02,
    max_condition: float = 1e6,
    threads: int | None = None,
) -> NoiseFit:
    """The fit with what it measured; ``covariance`` is on ``kspace``'s device and dtype."""
    k = as_slice_batch(kspace)
    sup = _support_array(support)
    knobs = _knobs(acs_size, kernel_size, eigen_threshold, sigma_threshold)
    try:
        if isinstance(k, np.ndarray):
            return _cpu_numpy(k, sup, support_policy, knobs, max_condition, threads)
        import torch

        if not isinstance(k, torch.Tensor):
            raise TypeError(f"kspace must be a torch.Tensor or numpy.ndarray, got {type(k).__name__}")
        from spectramr_io import dispatch

        info, cov = dispatch.op(
            "noise_fit", k.detach().contiguous(), sup=sup, policy=support_policy,
            max_condition=max_condition, threads=threads, **knobs,
        )  # fmt: skip
        return _wrap(info, cov)
    except (ValueError, RuntimeError) as e:
        raise _reraise(e) from None


def _cpu_numpy(
    k: np.ndarray, sup: np.ndarray, policy: str, knobs: dict, max_condition: float, threads: int | None
) -> NoiseFit:
    info, out = op_entries.noise_fit_numpy(k, sup, policy, max_condition, threads, knobs)
    return _wrap(info, out)


def fit_scan_covariance(kspace: Any, support: Any, *, support_policy: str = "band") -> Any:
    """:math:`\\Sigma_n` of one repetition, ``(C, C)`` on ``kspace``'s device and dtype."""
    return fit_covariance(kspace, support, support_policy=support_policy).covariance


def fit_scan_noise_covariance(
    kspace: Any, *, support_policy: str = "band", fit_slices: int = SIGMA_FIT_SLICES
) -> tuple[Any, int]:
    """``fit_scan_noise_covariance`` of ``m4raw_dataset``: the central slices, acquired columns.

    Returns ``(covariance, slices_fitted)``.
    """
    support = pe_support(kspace)
    slices = as_slice_batch(kspace)
    window = sigma_fit_window(slices.shape[0], fit_slices)
    central = slices[window.start : window.stop]
    return fit_scan_covariance(central, support, support_policy=support_policy), int(central.shape[0])


def noise_power(kspace: Any, fit_slices: int = 8, support: Any | None = None) -> float:
    """Mean per-coil noise variance ``trace(Sigma_n) / C`` of the central slices (``noise_units``).

    ``support`` overrides the acquired-line support read off this k-space (a registered copy's
    never-acquired lines are near zero, not zero).
    """
    slices = as_slice_batch(kspace)
    window = sigma_fit_window(slices.shape[0], fit_slices)
    central = slices[window.start : window.stop]
    cov = fit_scan_covariance(central, pe_support(central) if support is None else support)
    sigma2 = float(cov.diagonal().real.mean())
    if not sigma2 > 0:
        raise ValueError(f"noise fit returned a non-positive variance {sigma2}")
    return sigma2


def _c64(a: Any) -> np.ndarray:
    if not isinstance(a, np.ndarray):
        a = resolved(a.detach().cpu()).numpy()
    return np.ascontiguousarray(a.astype(np.complex64, copy=False))


def write_covariances(
    root: str | Path,
    groups: Mapping[str, tuple[str, Any]],
    support_policy: str,
    fit_slices: int = SIGMA_FIT_SLICES,
) -> Path:
    """Merge ``{group key: (fitted file name, Sigma_n)}`` into ``<root>/noise_covariance.json``.

    The layout, key and header of ``m4raw_noise_covariance_store``; the load-merge-publish runs
    under an exclusive lock and the file is published atomically. A group given again replaces the
    stored one. A CUDA covariance is copied to the host: writing a file is host work.
    """
    items = [(k, name, _c64(c)) for k, (name, c) in groups.items()]
    return Path(_native.write_noise_covariances(str(root), items, support_policy, fit_slices))


def read_covariances(
    root: str | Path, support_policy: str, fit_slices: int = SIGMA_FIT_SLICES
) -> dict[str, tuple[str, np.ndarray]]:
    """``{group key: (fitted file name, Sigma_n)}`` under ``root``; ``{}`` when none was written."""
    rows = _native.read_noise_covariances(str(root), support_policy, fit_slices)
    return {
        k: (f, np.asarray(flat, dtype=np.float32).reshape(c, c, 2).view(np.complex64)[..., 0])
        for k, f, c, flat in rows
    }
