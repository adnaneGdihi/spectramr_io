"""The entries of the coil ops of ``coverage.TENSOR_OPS``: tensors in, maps out, per backend.

``dispatch.op`` calls ``entry(k, **kw)`` and, on CUDA, adds ``frame=(ordinal, stream)``. The
validation and the numpy path stay in :mod:`spectramr_io.csm` and :mod:`spectramr_io.csm_calibrated`;
these adapters hold what depends on the tensor's device, so neither module reads it.
"""

from __future__ import annotations

from typing import Any

from spectramr_io import _native, csm, gpu_status
from spectramr_io.csm_calibrated import _SEED, _host, _Request
from spectramr_io.csm_espirit import ESPIRiTSubspace, _Raw
from spectramr_io.dispatch import resolved

_LOG_EPS, _LOG_CEILING = 1e-8, 30.0  # decompress_kspace_log's floor and ceiling


def power_iter_cpu(
    k: Any, *, kernel_size: int, num_iter: int, seed: int, threads: int | None = None
) -> Any:
    import torch

    def run(k4: Any) -> Any:
        return torch.from_numpy(
            csm._host(resolved(k4.contiguous()).numpy(), kernel_size, num_iter, seed, threads)
        )

    return csm._fold(k, run)


def power_iter_cuda(
    k: Any, *, kernel_size: int, num_iter: int, seed: int, frame: tuple[int, int],
    threads: int | None = None,
) -> Any:  # fmt: skip
    _complex64(k, "the CUDA power iteration")
    return csm._fold(
        k, lambda k4: csm._cuda(resolved(k4.contiguous()), kernel_size, num_iter, seed, frame)
    )


def calibrated_cpu(k: Any, *, req: _Request) -> Any:
    import torch

    return torch.from_numpy(_host(resolved(k.contiguous()).numpy(), req))


def calibrated_cuda(k: Any, *, req: _Request, frame: tuple[int, int]) -> Any:
    if req.method == "espirit":
        raise NotImplementedError(
            "coils:calibrated_maps has no CUDA ESPIRiT; ask for coils:espirit"
        )
    _complex64(k, "the CUDA calibrated maps")
    k = resolved(k.contiguous())

    def sizer(shape: Any, device: int, stream: int) -> int:
        return _native.gpu_csm_calibrated_workspace(shape, req.method, device, stream)

    shape, device, stream, work, out = csm._cuda_frame(k, frame, sizer)
    start = csm._device_start(_SEED, shape, k, frame) if req.method == "power_iter" else None
    _native.gpu_csm_calibrated(
        device, stream, k, start, out, shape, work, req.method, req.log_scaled,
        (req.acs, req.acs), req.kernel_size, req.eps,
    )  # fmt: skip
    return out


_ESPIRIT = "ESPIRiTSensitivityTransform"


def espirit_cpu(k: Any, *, req: _Request | _Raw) -> Any:
    if isinstance(req, _Request):
        return calibrated_cpu(k, req=req)
    import torch

    k = resolved(k.contiguous())
    h, w = k.shape[-2:]
    maps = torch.empty_like(k)
    sub = _subspace_like(k) if req.return_subspace else None
    rows, cols = (
        (n // 2 - min(a, n) // 2, n // 2 - min(a, n) // 2 + min(a, n))
        for a, n in zip(req.acs_size, (h, w), strict=True)
    )
    _native.espirit_maps_into(
        k.numpy(), maps.numpy(), rows, cols, req.kernel_size, req.sigma_threshold,
        req.eigen_threshold, req.phase_ref_coil, req.max_n_keep, req.threads,
        None if sub is None else tuple(t.numpy() for t in sub),
    )  # fmt: skip
    return maps if sub is None else ESPIRiTSubspace(maps, *sub)


def _subspace_like(k: Any) -> tuple[Any, Any, Any]:
    """Empty null projector and two eigenvalue maps for the ``(B, C, H, W)`` k-space ``k``."""
    b, c, h, w = k.shape
    null = k.new_empty((b, h, w, c, c))
    lead = k.real.new_empty((b, h, w))
    return null, lead, k.real.new_empty((b, h, w))


def espirit_cuda(k: Any, *, req: _Request | _Raw, frame: tuple[int, int]) -> Any:
    """ESPIRiT maps over the stage's kernels, unit coil RSS for a calibrated request and
    soft-weighted for a raw one; the stage's data checks fold into the device status record
    (``gpu.check()`` raises them), since raising here would wait for the GPU."""
    _complex64(k, "the CUDA ESPIRiT maps")
    k = resolved(k.contiguous())
    raw, sub, eps = None, None, 1e-8
    if isinstance(req, _Request):
        acs, eps = (req.acs, req.acs), req.eps
        if req.log_scaled:  # decompress_kspace_log, as torch ops on the caller's stream
            mag = k.abs()
            k = k * (mag.clamp(max=_LOG_CEILING).expm1() / mag.clamp(min=_LOG_EPS))
    else:
        acs = req.acs_size
        raw = (req.sigma_threshold, req.max_n_keep, req.phase_ref_coil)
        sub = _subspace_like(k) if req.return_subspace else None

    def sizer(shape: Any, device: int, stream: int) -> int:
        return _native.gpu_csm_espirit_workspace(
            shape, device, acs, req.kernel_size, req.eigen_threshold
        )

    shape, device, stream, work, out = csm._cuda_frame(k, frame, sizer)
    opts = {"acs_size": acs, "kernel_size": req.kernel_size,
            "eigen_threshold": req.eigen_threshold, "keys": ["kspace"], "strict": True}  # fmt: skip
    ids = tuple(f"item {i}" for i in range(shape[0]))
    record = gpu_status.reserve(_ESPIRIT, ids, k.device, (opts,) * shape[0], image="kspace")
    _native.gpu_csm_espirit(
        device, stream, k, out, shape, work, record,
        acs, req.kernel_size, req.eigen_threshold, eps, raw, sub,
    )  # fmt: skip
    gpu_status.landed(k.device)
    return out if sub is None else ESPIRiTSubspace(out, *sub)


def _complex64(k: Any, what: str) -> None:
    import torch

    if k.dtype != torch.complex64:
        raise NotImplementedError(
            f"{what} takes complex64 k-space (cuFFT here is C2C), got {k.dtype}; it does not "
            "copy to the host or narrow the dtype behind the caller's back"
        )
