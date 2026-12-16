"""The Toeplitz normal operator ``A^H W A`` of one 2-D trajectory, on the tensors' device.

``toeplitz_kernel(traj, size, weights)`` is ``torchkbnufft.calc_toeplitz_kernel(traj, size,
weights)`` (``norm=None``, the owners' window and ``2 N`` grid, the ``1 / (4 H W)`` of the inverse
DFT in the kernel, the lag ``-N`` cells zero, so real for real weights), and
``toeplitz_apply(khat, x)`` is ``torchkbnufft.ToepNufft()(x, khat)``. ``traj`` is ``(2, M)``
float32 in radians per voxel, ``weights`` ``(M,)`` or ``(1, M)`` float32, ``x`` complex64
``(..., H, W)`` with one trajectory shared by every item. Both are rows of
``coverage.TENSOR_OPS`` and run through ``dispatch.op``: the device of the tensors picks the CPU or
the CUDA entry, a tensor that requires grad raises (the ops are not differentiable), and nothing is
copied between host and device or narrowed to float32 behind the caller's back. The CUDA kernel build waits once, for the trajectory's range check; the CUDA apply
never synchronises the host.
"""

from __future__ import annotations

from collections.abc import MutableMapping, Sequence
from math import prod
from typing import Any

from spectramr_io import _native

KERNEL = "nufft:toeplitz_kernel"
APPLY = "nufft:toeplitz_apply"


def _trajectory(traj: Any, weights: Any) -> tuple[Any, Any]:
    import torch

    if traj.dim() != 2 or traj.shape[0] != 2 or traj.dtype != torch.float32:
        raise ValueError(
            f"{KERNEL}: traj must be (2, M) float32, got {tuple(traj.shape)} {traj.dtype}"
        )
    if weights is not None:
        if weights.dtype != torch.float32 or weights.numel() != traj.shape[1]:
            raise ValueError(
                f"{KERNEL}: weights must hold {traj.shape[1]} float32 values, got "
                f"{tuple(weights.shape)} {weights.dtype}"
            )
        if weights.dim() > 2 or (weights.dim() == 2 and weights.shape[0] != 1):
            raise ValueError(
                f"{KERNEL}: weights must be (M,) or (1, M), got {tuple(weights.shape)}"
            )
        weights = weights.detach().reshape(-1).contiguous()
    return traj.detach().contiguous(), weights


def _size(size: Sequence[int]) -> tuple[int, int]:
    h, w = (int(n) for n in size)
    if h <= 0 or w <= 0:
        raise ValueError(f"{KERNEL}: size must be two positive sides, got {tuple(size)}")
    return h, w


def _no_threads(name: str, threads: Any) -> None:
    if threads is not None:
        raise ValueError(f"{name}: threads is a host knob; the CUDA path has no thread pool")


def kernel_cpu(traj: Any, weights: Any = None, *, size: Sequence[int], threads: Any = None) -> Any:
    import torch

    traj, weights = _trajectory(traj, weights)
    h, w = _size(size)
    wt = None if weights is None else weights.numpy()
    return torch.from_numpy(
        _native.nufft2d_toeplitz_kernel(traj.numpy(), h, w, weights=wt, threads=threads)
    )


def kernel_cuda(
    traj: Any,
    weights: Any = None,
    *,
    size: Sequence[int],
    frame: tuple[int, int],
    threads: Any = None,
) -> Any:
    import torch

    from spectramr_io import gpu

    _no_threads(KERNEL, threads)
    gpu.init()
    traj, weights = _trajectory(traj, weights)
    h, w = _size(size)
    m = int(traj.shape[1])
    scratch_bytes, work_bytes = _native.nufft2d_cuda_toeplitz_kernel_bytes(frame[0], m, h, w)
    scratch = torch.empty(scratch_bytes, dtype=torch.uint8, device=traj.device)
    work = torch.empty(max(work_bytes, 1), dtype=torch.uint8, device=traj.device)
    khat = torch.empty((2 * h, 2 * w), dtype=torch.complex64, device=traj.device)
    _native.nufft2d_cuda_toeplitz_kernel(
        *frame, traj.data_ptr(), m, h, w, scratch.data_ptr(), work.data_ptr(), work_bytes,
        khat.data_ptr(), weights=0 if weights is None else weights.data_ptr(),
    )  # fmt: skip
    return khat


def _images(khat: Any, x: Any) -> tuple[Any, Any, int, int, int]:
    import torch

    if x.dim() < 2 or x.dtype != torch.complex64:
        raise ValueError(
            f"{APPLY}: x must be complex64 (..., H, W), got {tuple(x.shape)} {x.dtype}"
        )
    h, w = int(x.shape[-2]), int(x.shape[-1])
    if tuple(khat.shape) != (2 * h, 2 * w) or khat.dtype != torch.complex64:
        raise ValueError(
            f"{APPLY}: khat must be complex64 ({2 * h}, {2 * w}) for {h}x{w} images, got "
            f"{tuple(khat.shape)} {khat.dtype}"
        )
    return khat.detach().contiguous(), x.detach().contiguous(), prod(x.shape[:-2]), h, w


def apply_cpu(khat: Any, x: Any, *, threads: Any = None) -> Any:
    import torch

    khat, x, _, _, _ = _images(khat, x)
    out = torch.empty_like(x)
    _native.nufft2d_toeplitz_apply_into(khat.numpy(), x.numpy(), out.numpy(), threads=threads)
    return out


def apply_cuda(khat: Any, x: Any, *, frame: tuple[int, int], threads: Any = None) -> Any:
    import torch

    from spectramr_io import gpu

    _no_threads(APPLY, threads)
    gpu.init()
    khat, x, items, h, w = _images(khat, x)
    out = torch.empty_like(x)
    if items == 0:
        return out
    grid = torch.empty((items, 2 * h, 2 * w), dtype=torch.complex64, device=x.device)
    work_bytes = _native.nufft2d_cuda_toeplitz_apply_work_bytes(frame[0], h, w, items)
    work = torch.empty(max(work_bytes, 1), dtype=torch.uint8, device=x.device)
    _native.nufft2d_cuda_toeplitz_apply(
        *frame, khat.data_ptr(), h, w, x.data_ptr(), out.data_ptr(), grid.data_ptr(), items,
        work.data_ptr(), work_bytes,
    )  # fmt: skip
    return out


def toeplitz_kernel(
    traj: Any,
    size: Sequence[int],
    weights: Any = None,
    *,
    threads: Any = None,
    provenance: MutableMapping[str, Any] | None = None,
) -> Any:
    """The ``(2H, 2W)`` complex64 kernel DFT of ``traj`` for ``size = (H, W)`` images."""
    from spectramr_io import dispatch

    return dispatch.op(KERNEL, traj, weights, size=size, threads=threads, provenance=provenance)


def toeplitz_apply(
    khat: Any,
    x: Any,
    *,
    threads: Any = None,
    provenance: MutableMapping[str, Any] | None = None,
) -> Any:
    """``A^H W A x`` of every ``(H, W)`` item of ``x`` with the kernel of ``toeplitz_kernel``."""
    from spectramr_io import dispatch

    return dispatch.op(APPLY, khat, x, threads=threads, provenance=provenance)
