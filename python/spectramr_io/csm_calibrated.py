"""Calibrated coil maps: ``coil_sensitivity.estimate_smaps_calibrated`` of the owner.

``estimate_smaps_calibrated(kspace, *, log_scaled, method="power_iter", out_size=None, eps=1e-8,
**estimation_kwargs)`` has the owner's signature and serves every method of its
``estimate_smaps`` dispatch, through one table (:data:`METHODS`):

* ``power_iter``, ``espirit``, ``rss``: computed by the core (``coils::calibrated``): the k-space
  decompressed first when ``log_scaled``, confined to the centred ``acs_size`` block for the power
  iteration only, estimated (``kernel_size`` default 6, ``eigen_threshold`` 0.95, the power
  iteration's ``num_iter=10``, ``seed=0``), then normalised to unit coil RSS. The device picks the
  backend as in :mod:`spectramr_io.csm`; on CUDA (complex64) the power iteration and rss run as
  device kernels with no host copy, and ESPIRiT raises (its device stage is on the unmerged GPU-lane
  branch ``perf/l9e-gpu-coils``). ESPIRiT is complex64 on the host too.
* ``file``: the maps read from ``maps_path`` (``.pt``/``.pth``, ``.npy``, ``.nii``/``.nii.gz``) by the
  core's readers and made complex as ``load_csm_from_file`` does (a trailing axis of 2 is
  ``(re, im)``, otherwise real), resized onto ``out_size`` when it differs (bilinear,
  ``align_corners=False``) and normalised. Like the owner they stay on the host whatever the
  k-space's device, a torch tensor for a tensor input.
* ``pinn``: raises. ``estimate_csm_pinn`` fits a SIREN per item with Adam through autograd, which
  stays in torch (gradient boundary).
* ``none``: returns ``None``. Any other name raises ``ValueError`` naming the table.

``out_size`` other than the input's ``(H, W)`` raises for the computed methods (their maps are the
input's size, so the owner's resize never fires). ``acs_size`` passes through ``int`` as the owner's
does; keywords outside ``kernel_size``, ``acs_size``, ``eigen_threshold``, ``maps_path`` raise
``TypeError`` (the owner ignores them). The power iteration's refusals apply, plus a non-positive
``acs_size`` or a negative or NaN ``eps``. ``calibrated_maps`` returns the maps with the backend
that ran and the settings, for provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.csm import _DTYPES, _cuda_frame, _device_start, _host_start
from spectramr_io.csm_file import read_maps

__all__ = ["METHODS", "CalibratedMaps", "calibrated_maps", "estimate_smaps_calibrated"]

_KEYS = frozenset({"kernel_size", "acs_size", "eigen_threshold", "maps_path"})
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
    eigen_threshold: float
    eps: float


@dataclass(frozen=True)
class _Request:
    method: str
    log_scaled: bool
    acs: int
    kernel_size: int
    eigen_threshold: float
    maps_path: str | None
    out_size: tuple[int, int] | None
    eps: float
    threads: int | None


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
    """The owner's calibrated, unit-RSS maps of ``kspace`` (``None`` for ``"none"``)."""
    made = calibrated_maps(
        kspace, log_scaled=log_scaled, method=method, out_size=out_size, eps=eps,
        threads=threads, **estimation_kwargs,
    )  # fmt: skip
    return None if made is None else made.maps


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
    run = METHODS.get(method)
    if run is None:
        raise ValueError(
            f"Unknown sensitivity estimation method {method!r}. Valid: {', '.join(METHODS)}."
        )
    req = _request(method, log_scaled, out_size, eps, threads, estimation_kwargs)
    if not hasattr(kspace, "shape") or len(kspace.shape) != 4:
        raise ValueError(
            f"Expected 4D kspace (B, C, H, W), got {getattr(kspace, 'shape', type(kspace))}"
        )
    made = run(kspace, req)
    if made is None:
        return None
    maps, backend = made
    return CalibratedMaps(
        maps, backend, method, req.log_scaled, req.acs, req.kernel_size, req.eigen_threshold,
        req.eps,
    )  # fmt: skip


def _request(method, log_scaled, out_size, eps, threads, kwargs) -> _Request:
    unknown = set(kwargs) - _KEYS
    if unknown:
        raise TypeError(f"estimate_smaps_calibrated got unexpected keywords {sorted(unknown)}")
    acs, ks = int(kwargs.get("acs_size", 24)), int(kwargs.get("kernel_size", 6))  # type: ignore[call-overload]
    if acs < 1:
        raise ValueError(f"acs_size must be positive, got {acs}")
    if ks < 1:
        raise ValueError(f"kernel_size must be at least 1, got {ks}")
    if not eps >= 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    path = kwargs.get("maps_path")
    size = None if out_size is None else (int(out_size[0]), int(out_size[1]))
    return _Request(
        method, bool(log_scaled), acs, ks, float(kwargs.get("eigen_threshold", 0.95)),  # type: ignore[arg-type]
        None if path is None else str(path), size, float(eps), threads,
    )  # fmt: skip


def _computed(kspace: Any, req: _Request) -> tuple[Any, str]:
    if req.out_size is not None and req.out_size != tuple(kspace.shape[-2:]):
        raise NotImplementedError(
            f"out_size={req.out_size} differs from the k-space grid {tuple(kspace.shape[-2:])}; "
            f"the {req.method} maps are the input's size, so no resize applies"
        )
    if isinstance(kspace, np.ndarray):
        return _host(kspace, req), "cpu"
    torch = _torch_input(kspace)
    if kspace.device.type == "cpu":
        return torch.from_numpy(_host(kspace.contiguous().numpy(), req)), "cpu"
    if kspace.device.type != "cuda":
        raise NotImplementedError(
            f"calibrated maps have no {kspace.device.type} path; they run on cpu and cuda"
        )
    if kspace.dtype != torch.complex64:
        raise NotImplementedError(
            f"the CUDA calibrated maps take complex64 k-space, got {kspace.dtype}"
        )
    k = kspace.contiguous()

    def sizer(shape, device, stream):
        return _native.gpu_csm_calibrated_workspace(shape, req.method, device, stream)

    shape, device, stream, (work, need), out = _cuda_frame(k, sizer)
    start = _device_start(_SEED, shape, k) if req.method == "power_iter" else None
    _native.gpu_csm_calibrated(
        device, stream, k.data_ptr(), 0 if start is None else start.data_ptr(), out.data_ptr(),
        shape, work, need, req.method, req.log_scaled, (req.acs, req.acs), req.kernel_size,
        req.eps,
    )  # fmt: skip
    return out, "cuda"


def _host(k: np.ndarray, req: _Request) -> np.ndarray:
    if k.dtype.name not in _DTYPES:
        raise TypeError(f"calibrated maps take complex64 or complex128 k-space, got {k.dtype}")
    k = np.ascontiguousarray(k)
    out = np.empty_like(k)
    start = _host_start(_SEED, tuple(k.shape), k.dtype.name) if req.method == "power_iter" else None
    _native.csm_calibrated_into(
        k, start, out, req.method, req.log_scaled, (req.acs, req.acs), req.kernel_size,
        req.eigen_threshold, req.eps, threads=req.threads,
    )  # fmt: skip
    return out


def _file(kspace: Any, req: _Request) -> tuple[Any, str]:
    if not req.maps_path:
        raise ValueError("estimation method='file' requires maps_path")
    maps = read_maps(req.maps_path)
    if maps.ndim != 4:
        raise ValueError(
            f"maps from {req.maps_path!r} are {maps.shape}; the resize and the coil-RSS "
            "normalisation need (B, C, H, W)"
        )
    ho, wo = req.out_size if req.out_size is not None else maps.shape[-2:]
    out = np.empty((*maps.shape[:2], ho, wo), dtype=maps.dtype)
    _native.csm_finish_into(maps, out, req.eps, threads=req.threads)
    if isinstance(kspace, np.ndarray):
        return out, "cpu"
    return _torch_input(kspace).from_numpy(out), "cpu"


def _pinn(kspace: Any, req: _Request) -> None:
    raise NotImplementedError(
        "estimate_smaps_calibrated(method='pinn') stays in torch: estimate_csm_pinn fits a SIREN "
        "per item with Adam through autograd, which spectramr_io does not port (gradient boundary)"
    )


def _none(kspace: Any, req: _Request) -> None:
    return None


def _torch_input(kspace: Any) -> Any:
    import torch

    if not isinstance(kspace, torch.Tensor):
        raise TypeError(
            f"kspace must be a numpy array or a torch tensor, got {type(kspace).__name__}"
        )
    if kspace.requires_grad:
        raise ValueError("calibrated maps are not differentiable here; pass kspace.detach()")
    return torch


#: ``estimate_smaps``'s methods -> their runner; the computed names come from the core's table.
METHODS: dict[str, Any] = {
    "none": _none,
    **dict.fromkeys(_native.csm_calibrated_methods(), _computed),
    "pinn": _pinn,
    "file": _file,
}
