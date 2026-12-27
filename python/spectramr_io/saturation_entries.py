"""The entries of the ``saturation:prepare`` op of ``coverage.TENSOR_OPS``: the maps of the cells in,
the weight ``(image, *cells)`` of ``kernels/saturation`` out. The CPU entry runs the Rust kernel, the
CUDA entry its NVRTC twin on torch's stream; there the maps are never read back, and the one
device-to-host read is the flag of the maps' check."""

from __future__ import annotations

from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import resolved

__all__ = ["PREPARE", "prepare_cpu", "prepare_cuda"]

#: The op's row in ``coverage.TENSOR_OPS``.
PREPARE = "saturation:prepare"


def _flat(tensors: tuple[Any, ...]) -> tuple[list[Any], Any]:
    """t1_ms, t2_ms, pd, ppm, b0_hz, b1_scale and the pool rows, one cell after the other; the two
    fields may have a first dimension, the rows that ``spec`` gives to its images."""
    flat = [resolved(t.detach()).contiguous().flatten() for t in tensors]
    return flat[:-1], flat[-1]


def prepare_cpu(*tensors: Any, spec: Any, threads: int | None = None) -> Any:
    import torch

    maps, pools = _flat(tensors)
    out = torch.empty((spec.images(), maps[2].numel()), dtype=torch.float32)
    spec.prepare_cpu(
        [m.numpy() for m in maps], pools.numpy(), out.flatten().numpy(), threads=threads
    )
    return out.reshape(-1, *tensors[2].shape)


def prepare_cuda(
    *tensors: Any, spec: Any, frame: tuple[int, int], threads: int | None = None
) -> Any:
    import torch

    from spectramr_io import gpu

    gpu.init()
    maps, pools = _flat(tensors)
    device, cells = pools.device, maps[2].numel()
    table = torch.tensor(spec.flat(), dtype=torch.float64).to(device)
    size = _native.gpu_saturation_scratch(spec, cells)
    scratch = torch.empty(size, dtype=torch.float64, device=device)
    out = torch.empty((spec.images(), cells), dtype=torch.float32, device=device)
    status = torch.zeros(1, dtype=torch.int32, device=device)
    _native.gpu_saturation_prepare(
        spec, *frame, table, maps, pools, scratch, out, status, cells
    )  # fmt: skip
    _native.saturation_refusal(int(status.item()))
    return out.reshape(-1, *tensors[2].shape)
