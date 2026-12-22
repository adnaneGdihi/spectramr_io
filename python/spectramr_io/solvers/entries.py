"""The CPU and CUDA entries of ``solvers:solve`` (``coverage.TENSOR_OPS``): one row for every
method, since a method is one generic function on both."""

from __future__ import annotations

from typing import Any

from spectramr_io import _native
from spectramr_io.solvers.call import Call


def solve_cpu(
    kspace: Any, *, method: str, call: Call, params: dict[str, Any], threads: int | None = None
) -> tuple[Any, Any]:
    """The image and the ``(stats, items)`` record of ``method`` on the host."""
    import torch

    image = torch.empty(call.output, dtype=torch.complex64)
    stats = torch.empty((len(_native.solver_stats()), call.shapes["dims"][0]), dtype=torch.float64)
    _native.solver_solve_into(
        method,
        call.shapes,
        kspace.numpy(),
        call.root().numpy(),
        image.numpy(),
        stats.numpy(),
        **{k: t.numpy() for k, t in call.others.items()},
        params=params,
        threads=threads,
    )
    return image, stats


def solve_cuda(
    kspace: Any,
    *,
    method: str,
    call: Call,
    params: dict[str, Any],
    frame: tuple[int, int],
    threads: int | None = None,
) -> tuple[Any, Any]:
    """The same on the device, over one workspace from torch's allocator."""
    import torch

    from spectramr_io import gpu

    gpu.init()
    dev = kspace.device
    image = torch.empty(call.output, dtype=torch.complex64, device=dev)
    items = call.shapes["dims"][0]
    stats = torch.empty((len(_native.solver_stats()), items), dtype=torch.float64, device=dev)
    held = {"kspace": kspace, "mask": call.root(), "x": image, "stats": stats, **call.others}
    ptrs = {k: t.data_ptr() for k, t in held.items()}
    host = call.host_mask
    need = _native.gpu_solver_workspace(frame[0], method, call.shapes, ptrs, host, params)
    # Freed after the enqueue: torch's allocator reuses it in stream order.
    work = torch.empty(need + 255, dtype=torch.uint8, device=dev)
    base = -(-work.data_ptr() // 256) * 256
    _native.gpu_solver_solve(frame, method, call.shapes, ptrs, (base, need), host, params)
    return image, stats
