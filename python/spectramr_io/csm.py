"""Power-iteration coil sensitivity maps: ``coil_sensitivity.estimate_csm_power_iter`` of the owner.

``estimate_csm_power_iter(kspace, num_coils, kernel_size=7, num_iter=10, seed=0)`` has the owner's
signature and returns what it returns: complex maps of ``kspace``'s shape, ``(B, C, H, W)`` or
``(B, C, H, W, D)`` (the depth folded into the batch and back, as the owner does).
``power_iter_maps`` returns the same maps with the backend that ran and the settings, for
provenance.

* The tensor's device picks the backend through ``dispatch.op("coils:power_iter")``: numpy arrays
  and CPU tensors run the host code (complex64 or complex128), CUDA tensors the device code
  (complex64). Neither falls back to the other; ``PowerIterMaps.backend`` stamps which ran. A
  complex128 CUDA tensor raises.
* The start vector is the owner's: ``torch.randn`` from a CPU generator seeded with ``seed``,
  reproduced bitwise by the core without torch (``csm_power_start``), on every device. The owner
  draws on the tensor's device, so on CUDA its start comes from torch's CUDA generator and its
  maps differ from these as much as from its own CPU maps: by the per-pixel phase, and where the
  smoothed inner product is small, by its start-dependent modulus too.
* The start depends only on the seed and the shape, so it is cached per (seed, shape, dtype) on
  the host and per (device, stream): a training loop with a fixed slice shape draws it once.
* Differences from the owner, all refusals: a ``num_coils`` other than the coil axis (the owner
  ignores it), a negative ``num_iter`` (the owner returns the random start),
  ``kernel_size < 1``, a real or integer dtype (the owner converts), a tensor that requires grad
  (nothing is differentiated through these maps; detach first), and fewer than 8 complex values in
  total (torch draws those serially).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from spectramr_io import _native, dispatch

__all__ = ["PowerIterMaps", "estimate_csm_power_iter", "power_iter_maps"]

_DTYPES = ("complex64", "complex128")
_DEVICE_STARTS: OrderedDict[tuple, Any] = OrderedDict()
_DEVICE_CACHE = 4


@dataclass(frozen=True)
class PowerIterMaps:
    """Maps and how they were made (for provenance)."""

    maps: Any
    backend: str
    kernel_size: int
    num_iter: int
    seed: int


def estimate_csm_power_iter(
    kspace: Any,
    num_coils: int,
    kernel_size: int = 7,
    num_iter: int = 10,
    seed: int = 0,
    *,
    threads: int | None = None,
) -> Any:
    """The owner's power-iteration maps of ``kspace`` on its device."""
    return power_iter_maps(kspace, num_coils, kernel_size, num_iter, seed, threads=threads).maps


@lru_cache(maxsize=8)
def _host_start(seed: int, shape: tuple[int, int, int, int], dtype: str) -> np.ndarray:
    start = _native.csm_power_start(seed, shape, dtype)
    start.flags.writeable = False
    return start


def _device_start(
    seed: int, shape: tuple[int, int, int, int], kspace: Any, frame: tuple[int, int]
) -> Any:
    # One copy per stream: the copy is issued on the stream that reads it, so no cross-stream fence.
    import torch

    key = (seed, shape, str(kspace.dtype), str(kspace.device), frame[1])
    hit = _DEVICE_STARTS.get(key)
    if hit is None:
        host = _host_start(seed, shape, str(kspace.dtype).removeprefix("torch."))
        hit = torch.from_numpy(host.copy()).to(kspace.device)
        _DEVICE_STARTS[key] = hit
        while len(_DEVICE_STARTS) > _DEVICE_CACHE:
            _DEVICE_STARTS.popitem(last=False)
    _DEVICE_STARTS.move_to_end(key)
    return hit


def _check(shape: tuple[int, ...], num_coils: int, kernel_size: int, num_iter: int) -> None:
    if len(shape) not in (4, 5):
        raise ValueError(f"Expected 4D kspace, got {len(shape)}D")
    if num_coils != shape[1]:
        raise ValueError(f"kspace has {shape[1]} coils but num_coils={num_coils}")
    if kernel_size < 1:
        raise ValueError(f"kernel_size must be at least 1, got {kernel_size}")
    if num_iter < 0:
        raise ValueError(
            f"num_iter must be >= 0, got {num_iter}; the owner would return its random start"
        )


def power_iter_maps(
    kspace: Any,
    num_coils: int,
    kernel_size: int = 7,
    num_iter: int = 10,
    seed: int = 0,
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
        maps = _fold(kspace, lambda k: _host(k, kernel_size, num_iter, seed, threads))
        return PowerIterMaps(maps, "cpu", kernel_size, num_iter, seed)
    import torch

    if not isinstance(kspace, torch.Tensor):
        raise TypeError(
            f"kspace must be a numpy array or a torch tensor, got {type(kspace).__name__}"
        )
    if kspace.requires_grad:
        raise ValueError("power-iteration maps are not differentiable here; pass kspace.detach()")
    prov: dict[str, Any] = {}
    maps = dispatch.op(
        "coils:power_iter", kspace, kernel_size=kernel_size, num_iter=num_iter, seed=seed,
        threads=threads, provenance=prov,
    )  # fmt: skip
    return PowerIterMaps(maps, prov["backends"]["coils:power_iter"], kernel_size, num_iter, seed)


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


def _host(
    k: np.ndarray, kernel_size: int, num_iter: int, seed: int, threads: int | None
) -> np.ndarray:
    if k.dtype.name not in _DTYPES:
        raise TypeError(f"power-iteration maps take complex64 or complex128 k-space, got {k.dtype}")
    k = np.ascontiguousarray(k)
    out = np.empty_like(k)
    start = _host_start(seed, tuple(k.shape), k.dtype.name)
    _native.csm_power_iter_into(k, start, out, kernel_size, num_iter, threads=threads)
    return out


def _cuda(k: Any, kernel_size: int, num_iter: int, seed: int, frame: tuple[int, int]) -> Any:
    shape, device, stream, (work, need), out = _cuda_frame(k, frame)
    start = _device_start(seed, shape, k, frame)
    _native.gpu_csm_power_iter(
        device, stream, k.data_ptr(), start.data_ptr(), out.data_ptr(), shape,
        work.data_ptr(), need, kernel_size, num_iter,
    )  # fmt: skip
    return out


def _cuda_frame(
    k: Any, frame: tuple[int, int], workspace: Any = None
) -> tuple[tuple[int, ...], int, int, tuple[Any, int], Any]:
    """The shape, ordinal, stream, a 256-aligned workspace ``(tensor, bytes)`` and the output;
    ``workspace(shape, device, stream)`` sizes it (the power iteration's by default).

    The caller holds the workspace tensor until its launch is enqueued: freed earlier, the caching
    allocator hands the block to the next allocation on the stream (the start upload) and the
    kernels overwrite it."""
    import torch

    from spectramr_io import gpu

    gpu.init()
    shape = tuple(k.shape)
    device, stream = frame
    need = (workspace or _native.gpu_csm_power_workspace)(shape, device, stream)
    work = torch.empty(need + 256, dtype=torch.uint8, device=k.device)
    out = torch.empty_like(k)
    off = -work.data_ptr() % 256
    return shape, device, stream, (work[off : off + need], need), out
