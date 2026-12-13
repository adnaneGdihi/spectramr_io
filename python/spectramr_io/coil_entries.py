"""The entries of the coil ops of ``coverage.TENSOR_OPS``: tensors in, maps out, per backend.

``dispatch.op`` calls ``entry(k, **kw)`` and, on CUDA, adds ``frame=(ordinal, stream)``. The
validation and the numpy path stay in :mod:`spectramr_io.csm` and :mod:`spectramr_io.csm_calibrated`;
these adapters hold what depends on the tensor's device, so neither module reads it.
"""

from __future__ import annotations

from typing import Any

from spectramr_io import _native, csm
from spectramr_io.csm_calibrated import _SEED, _host, _Request


def power_iter_cpu(
    k: Any, *, kernel_size: int, num_iter: int, seed: int, threads: int | None = None
) -> Any:
    import torch

    def run(k4: Any) -> Any:
        return torch.from_numpy(
            csm._host(k4.contiguous().numpy(), kernel_size, num_iter, seed, threads)
        )

    return csm._fold(k, run)


def power_iter_cuda(
    k: Any, *, kernel_size: int, num_iter: int, seed: int, frame: tuple[int, int],
    threads: int | None = None,
) -> Any:  # fmt: skip
    _complex64(k, "the CUDA power iteration")
    return csm._fold(k, lambda k4: csm._cuda(k4.contiguous(), kernel_size, num_iter, seed, frame))


def calibrated_cpu(k: Any, *, req: _Request) -> Any:
    import torch

    return torch.from_numpy(_host(k.contiguous().numpy(), req))


def calibrated_cuda(k: Any, *, req: _Request, frame: tuple[int, int]) -> Any:
    if req.method == "espirit":
        raise NotImplementedError(
            "coils:calibrated_maps has no CUDA ESPIRiT; ask for coils:espirit (S4-F)"
        )
    _complex64(k, "the CUDA calibrated maps")
    k = k.contiguous()

    def sizer(shape: Any, device: int, stream: int) -> int:
        return _native.gpu_csm_calibrated_workspace(shape, req.method, device, stream)

    shape, device, stream, (work, need), out = csm._cuda_frame(k, frame, sizer)
    start = csm._device_start(_SEED, shape, k, frame) if req.method == "power_iter" else None
    _native.gpu_csm_calibrated(
        device, stream, k.data_ptr(), 0 if start is None else start.data_ptr(), out.data_ptr(),
        shape, work, need, req.method, req.log_scaled, (req.acs, req.acs), req.kernel_size,
        req.eps,
    )  # fmt: skip
    return out


def _complex64(k: Any, what: str) -> None:
    import torch

    if k.dtype != torch.complex64:
        raise NotImplementedError(
            f"{what} takes complex64 k-space (cuFFT here is C2C), got {k.dtype}; it does not "
            "copy to the host or narrow the dtype behind the caller's back"
        )
