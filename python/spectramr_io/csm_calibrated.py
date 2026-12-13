"""Calibrated coil maps: ``coil_sensitivity.estimate_smaps_calibrated`` of the owner.

``estimate_smaps_calibrated(kspace, *, log_scaled, method="power_iter", out_size=None, eps=1e-8,
**estimation_kwargs)`` has the owner's signature and returns what it returns for
``method="power_iter"``: ``(B, C, H, W)`` complex maps with unit coil RSS, calibrated from the
central ``acs_size x acs_size`` block (``acs_size`` default 24, ``kernel_size`` default 6, the
owner's ``num_iter=10`` and ``seed=0``), the k-space decompressed first when ``log_scaled``.
``calibrated_maps`` returns the same maps with the backend and the settings, for provenance.

* The device picks the backend as in :mod:`spectramr_io.csm` (numpy or CPU tensor: host,
  complex64/complex128; CUDA tensor: device, complex64), and the start is the same pinned
  CPU-generator draw on every device. The device path is one launch sequence: the ACS block and
  the decompression are read in the load kernel and the unit-RSS normalisation runs in the last
  step's kernel, with no copy to or from the host.
* ``method="none"`` returns ``None`` as the owner does. Every other method raises by name: only
  the power iteration is ported here.
* ``out_size``: the owner's bilinear resize never fires for the power iteration (its maps are the
  input's size), so ``None`` and the input's own ``(H, W)`` are accepted and any other size raises.
* ``eigen_threshold`` and ``maps_path`` are accepted and unused, as in the owner's power-iteration
  branch; any other keyword raises ``TypeError``. ``acs_size`` passes through ``int`` as the owner's
  does. The refusals of :func:`spectramr_io.csm.estimate_csm_power_iter` apply, plus a
  non-positive ``acs_size`` or a negative or NaN ``eps``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.csm import _DTYPES, _cuda_frame, _device_start, _host_start

__all__ = ["CalibratedMaps", "calibrated_maps", "estimate_smaps_calibrated"]

_UNUSED = frozenset({"eigen_threshold", "maps_path"})
_SEED = 0


@dataclass(frozen=True)
class CalibratedMaps:
    """Maps and how they were made (for provenance)."""

    maps: Any
    backend: str
    method: str
    log_scaled: bool
    acs_size: int
    kernel_size: int
    eps: float


def estimate_smaps_calibrated(
    kspace: Any,
    *,
    log_scaled: bool,
    method: str = "power_iter",
    out_size: tuple[int, int] | None = None,
    eps: float = 1e-8,
    threads: int | None = None,
    **estimation_kwargs: object,
) -> Any:
    """The owner's calibrated, unit-RSS maps of ``kspace`` on its device (``None`` for ``"none"``)."""
    made = calibrated_maps(
        kspace, log_scaled=log_scaled, method=method, out_size=out_size, eps=eps,
        threads=threads, **estimation_kwargs,
    )  # fmt: skip
    return None if made is None else made.maps


def _settings(kwargs: dict[str, object]) -> tuple[int, int]:
    unknown = set(kwargs) - _UNUSED - {"kernel_size", "acs_size"}
    if unknown:
        raise TypeError(f"estimate_smaps_calibrated got unexpected keywords {sorted(unknown)}")
    acs, ks = int(kwargs.get("acs_size", 24)), int(kwargs.get("kernel_size", 6))  # type: ignore[call-overload]
    if acs < 1:
        raise ValueError(f"acs_size must be positive, got {acs}")
    if ks < 1:
        raise ValueError(f"kernel_size must be at least 1, got {ks}")
    return acs, ks


def calibrated_maps(
    kspace: Any,
    *,
    log_scaled: bool,
    method: str = "power_iter",
    out_size: tuple[int, int] | None = None,
    eps: float = 1e-8,
    threads: int | None = None,
    **estimation_kwargs: object,
) -> CalibratedMaps | None:
    """``estimate_smaps_calibrated`` with the backend that ran (``"cpu"`` or ``"cuda"``)."""
    if method == "none":
        return None
    if method != "power_iter":
        raise NotImplementedError(
            f"estimate_smaps_calibrated(method={method!r}) is not ported; only 'power_iter' "
            "(and 'none') run in spectramr_io"
        )
    acs, ks = _settings(estimation_kwargs)
    if not hasattr(kspace, "shape") or len(kspace.shape) != 4:
        raise ValueError(
            f"Expected 4D kspace (B, C, H, W), got {getattr(kspace, 'shape', type(kspace))}"
        )
    if out_size is not None and tuple(out_size) != tuple(kspace.shape[-2:]):
        raise NotImplementedError(
            f"out_size={tuple(out_size)} differs from the k-space grid {tuple(kspace.shape[-2:])}; "
            "the power-iteration maps are the input's size and no resize is ported"
        )
    if not eps >= 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    args = (bool(log_scaled), (acs, acs), ks, float(eps))
    if isinstance(kspace, np.ndarray):
        maps, backend = _host(kspace, args, threads), "cpu"
    else:
        maps, backend = _tensor(kspace, args, threads)
    return CalibratedMaps(maps, backend, method, bool(log_scaled), acs, ks, float(eps))


def _tensor(kspace: Any, args: tuple, threads: int | None) -> tuple[Any, str]:
    import torch

    if not isinstance(kspace, torch.Tensor):
        raise TypeError(
            f"kspace must be a numpy array or a torch tensor, got {type(kspace).__name__}"
        )
    if kspace.requires_grad:
        raise ValueError("calibrated maps are not differentiable here; pass kspace.detach()")
    if kspace.device.type == "cpu":
        return torch.from_numpy(_host(kspace.contiguous().numpy(), args, threads)), "cpu"
    if kspace.device.type != "cuda":
        raise NotImplementedError(
            f"calibrated maps have no {kspace.device.type} path; they run on cpu and cuda"
        )
    if kspace.dtype != torch.complex64:
        raise NotImplementedError(
            f"the CUDA calibrated maps take complex64 k-space, got {kspace.dtype}"
        )
    k = kspace.contiguous()
    shape, device, stream, (work, need), out = _cuda_frame(k)
    start = _device_start(_SEED, shape, k)
    _native.gpu_csm_calibrated(
        device, stream, k.data_ptr(), start.data_ptr(), out.data_ptr(), shape, work, need, *args,
    )  # fmt: skip
    return out, "cuda"


def _host(k: np.ndarray, args: tuple, threads: int | None) -> np.ndarray:
    if k.dtype.name not in _DTYPES:
        raise TypeError(f"calibrated maps take complex64 or complex128 k-space, got {k.dtype}")
    k = np.ascontiguousarray(k)
    out = np.empty_like(k)
    start = _host_start(_SEED, tuple(k.shape), k.dtype.name)
    _native.csm_calibrated_into(k, start, out, *args, threads=threads)
    return out
