"""Coil sensitivity maps by power iteration on the local coil covariance (Walsh et al.,
Magn Reson Med 2000;43:682-690).

``estimate_csm_power_iter(kspace, num_coils, kernel_size=7, num_iter=10)`` returns complex maps of
``kspace``'s shape, ``(B, C, H, W)`` or ``(B, C, H, W, D)`` (the depth folded into the batch and
back). ``power_iter_maps`` returns the same maps with the backend that ran and the settings, for
provenance.

* The map of a pixel is the eigenvector with the largest eigenvalue of ``R = box(x x^H)``: the
  ``C x C`` products of the coil images ``x`` averaged over a ``kernel_size x kernel_size`` window
  (rows and columns ``i - k // 2 .. i - k // 2 + k - 1``, even and odd). Outside the image the coil
  images count as zero, so the window shrinks at the border. A larger window averages more noise
  away and follows the sensitivities less closely.
* ``num_iter`` steps ``v <- R v / ||R v||`` start from one reference vector per slice, its dominant
  virtual coil, and the error falls by the ratio of the second to the first eigenvalue per step.
  Nothing is random, so there is no seed.
* The maps have unit norm over the coils, and their phase is the one relative to the reference: as
  smooth as the sensitivities wherever these are not orthogonal to it. A pixel whose window holds
  no signal is zero in every coil. A slice with a NaN or an infinity is NaN throughout.
* The scale of ``kspace`` does not matter.
* The tensor's device picks the backend through ``dispatch.op("coils:power_iter")``: numpy arrays
  and CPU tensors run the host code (complex64 or complex128), CUDA tensors the device code
  (complex64, at most 128 coils). Neither falls back to the other; ``PowerIterMaps.backend``
  stamps which ran. A complex128 CUDA tensor raises.
* Refused: a ``num_coils`` other than the coil axis, ``num_iter`` or ``kernel_size`` below 1, a real
  or integer dtype, a tensor that requires grad (nothing is differentiated through these maps;
  detach first).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io import _native, dispatch

__all__ = ["PowerIterMaps", "estimate_csm_power_iter", "power_iter_maps"]

_DTYPES = ("complex64", "complex128")


@dataclass(frozen=True)
class PowerIterMaps:
    """Maps and how they were made (for provenance)."""

    maps: Any
    backend: str
    kernel_size: int
    num_iter: int


def estimate_csm_power_iter(
    kspace: Any,
    num_coils: int,
    kernel_size: int = 7,
    num_iter: int = 10,
    *,
    threads: int | None = None,
) -> Any:
    """The power-iteration maps of ``kspace`` on its device."""
    return power_iter_maps(kspace, num_coils, kernel_size, num_iter, threads=threads).maps


def _check(shape: tuple[int, ...], num_coils: int, kernel_size: int, num_iter: int) -> None:
    if len(shape) not in (4, 5):
        raise ValueError(f"Expected 4D kspace, got {len(shape)}D")
    if num_coils != shape[1]:
        raise ValueError(f"kspace has {shape[1]} coils but num_coils={num_coils}")
    if kernel_size < 1:
        raise ValueError(f"kernel_size must be at least 1, got {kernel_size}")
    if num_iter < 1:
        raise ValueError(f"num_iter must be at least 1, got {num_iter}")


def power_iter_maps(
    kspace: Any,
    num_coils: int,
    kernel_size: int = 7,
    num_iter: int = 10,
    *,
    threads: int | None = None,
) -> PowerIterMaps:
    """``estimate_csm_power_iter`` with the backend that ran (``"cpu"`` or ``"cuda"``)."""
    if not hasattr(kspace, "shape"):
        raise TypeError(
            f"kspace must be a numpy array or a torch tensor, got {type(kspace).__name__}"
        )
    shape = tuple(kspace.shape)
    _check(shape, num_coils, kernel_size, num_iter)
    if isinstance(kspace, np.ndarray):
        maps = _fold(kspace, lambda k: _host(k, kernel_size, num_iter, threads))
        return PowerIterMaps(maps, "cpu", kernel_size, num_iter)
    import torch

    if not isinstance(kspace, torch.Tensor):
        raise TypeError(
            f"kspace must be a numpy array or a torch tensor, got {type(kspace).__name__}"
        )
    if kspace.requires_grad:
        raise ValueError("power-iteration maps are not differentiable here; pass kspace.detach()")
    prov: dict[str, Any] = {}
    maps = dispatch.op(
        "coils:power_iter", kspace, kernel_size=kernel_size, num_iter=num_iter, threads=threads,
        provenance=prov,
    )  # fmt: skip
    return PowerIterMaps(maps, prov["backends"]["coils:power_iter"], kernel_size, num_iter)


def _fold(kspace: Any, run: Any) -> Any:
    """``run`` on ``(B, C, H, W)``; a 5-D ``(B, C, H, W, D)`` is folded to ``(B D, C, H, W)`` and back."""
    if kspace.ndim == 4:
        return run(kspace)
    b, c, h, w, d = kspace.shape
    if isinstance(kspace, np.ndarray):
        flat = np.ascontiguousarray(kspace.transpose(0, 4, 1, 2, 3)).reshape(b * d, c, h, w)
        return run(flat).reshape(b, d, c, h, w).transpose(0, 2, 3, 4, 1)
    flat = kspace.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)
    return run(flat).view(b, d, c, h, w).permute(0, 2, 3, 4, 1)


def _host(k: np.ndarray, kernel_size: int, num_iter: int, threads: int | None) -> np.ndarray:
    if k.dtype.name not in _DTYPES:
        raise TypeError(f"power-iteration maps take complex64 or complex128 k-space, got {k.dtype}")
    k = np.ascontiguousarray(k)
    out = np.empty_like(k)
    _native.csm_power_iter_into(k, out, kernel_size, num_iter, threads=threads)
    return out


def _cuda(k: Any, kernel_size: int, num_iter: int, frame: tuple[int, int]) -> Any:
    def sizer(shape: Any, device: int, stream: int) -> int:
        return _native.gpu_csm_power_workspace(shape, device, stream, kernel_size)

    shape, device, stream, work, out = _cuda_frame(k, frame, sizer)
    _native.gpu_csm_power_iter(device, stream, k, out, shape, work, kernel_size, num_iter)
    return out


def _cuda_frame(
    k: Any, frame: tuple[int, int], workspace: Any
) -> tuple[tuple[int, ...], int, int, Any, Any]:
    """The shape, ordinal, stream, a 256-aligned workspace tensor and the output;
    ``workspace(shape, device, stream)`` sizes it.

    The caller holds the workspace tensor until its launch is enqueued: freed earlier, the caching
    allocator hands the block to the next allocation on the stream and the kernels overwrite it."""
    import torch

    from spectramr_io import gpu

    gpu.init()
    shape = tuple(k.shape)
    device, stream = frame
    need = workspace(shape, device, stream)
    work = torch.empty(need + 256, dtype=torch.uint8, device=k.device)
    out = torch.empty_like(k)
    off = -work.data_ptr() % 256
    return shape, device, stream, work[off : off + need], out
