"""The volume degradations on a ``(B, C, D, H, W)`` batch, on the tensor's own device.

``degrade_volume`` picks the backend from ``x``: a CUDA tensor runs the device kernels
(``--features cuda`` wheel; a build without them raises), a numpy array or CPU tensor the host's
``degrade_volume_into``. Both run the same host plan, so the draws, the checks and the refusals are
one. On CUDA nothing waits for the device: the call is enqueued on ``x``'s device's current stream,
and a singular parallel-imaging solve, where the host raises, is reported by ``gpu_status.check``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import refuse_flagged, resolved


def degrade_volume(
    axis: str,
    x: Any,
    theta: float,
    master_seed: int,
    geometry: Mapping[str, Any],
    *,
    options: Mapping[str, Any] | None = None,
    inputs: Mapping[str, Any] | None = None,
    out: Any | None = None,
) -> Any:
    """``axis`` at ``theta`` on ``x`` into ``out`` (allocated like ``x`` when not given)."""
    opts = dict(options) if options else None
    inp = dict(inputs) if inputs else None
    geom = dict(geometry)
    if getattr(x, "is_cuda", False):
        return _device(axis, x, theta, master_seed, geom, opts, inp, out)
    import numpy as np

    xa = resolved(x).numpy() if hasattr(x, "numpy") else np.asarray(x)
    if out is None:
        out = np.empty_like(xa)
    oa = refuse_flagged(out, "degrade_volume").numpy() if hasattr(out, "numpy") else out
    _native.degrade_volume_into(axis, xa, oa, float(theta), master_seed, geom, opts, None, inp)
    return out


def _device(axis, x, theta, master_seed, geom, opts, inp, out):
    import torch

    from spectramr_io import dispatch, gpu, gpu_status

    if not hasattr(_native, "gpu_degrade_volume"):
        raise RuntimeError(
            "degrade_volume: x is a CUDA tensor and this spectramr_io build has no CUDA kernels "
            "(build with --features cuda); not falling back to the host"
        )
    gpu.init()
    if x.dtype not in (torch.complex64, torch.float32) or x.dim() != 5 or not x.is_contiguous():
        raise ValueError(
            f"x must be a contiguous complex64 or float32 (B, C, D, H, W) tensor, got "
            f"{x.dtype} {tuple(x.shape)}"
        )
    if out is None:
        out = torch.empty_like(x)
    if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must have x's shape, dtype and device")
    dispatch.refuse_flagged(out, "degrade_volume")
    lo, hi = x.data_ptr(), x.data_ptr() + x.numel() * x.element_size()
    if out.data_ptr() < hi and lo < out.data_ptr() + out.numel() * out.element_size():
        raise ValueError("out overlaps x; the volume stage writes out while it reads x")
    dev, shape = x.device.index, list(x.shape)
    dtype = str(x.dtype).removeprefix("torch.")
    nbytes = _native.gpu_degrade_volume_workspace(
        axis, shape, dtype, dev, float(theta), master_seed, geom, opts, inp
    )
    ws = torch.empty(nbytes, dtype=torch.uint8, device=x.device)
    stream = dispatch.frame(x.device)[1]
    status, rec = None, None
    if _native.gpu_degrade_reasons("physics_registry", axis):
        status = torch.empty(shape[0], dtype=torch.int32, device=x.device)
        rec = gpu_status.reserve(f"physics_registry/{axis}", (), x.device)
    _native.gpu_degrade_volume(
        axis,
        dev,
        stream,
        resolved(x),
        out,
        shape,
        dtype,
        float(theta),
        master_seed,
        geom,
        ws,
        opts,
        inp,
        status=status,
        record=rec,
    )
    if status is not None:
        gpu_status.landed(x.device)
    return out
