"""The CPU and CUDA entries of ``solvers:solve`` (``coverage.TENSOR_OPS``): one row for every
method, since a method is one generic function on both."""

from __future__ import annotations

from typing import Any

from spectramr_io import _native
from spectramr_io.solvers.call import Call


def solve_cpu(
    data: Any, *, method: str, call: Call, params: dict[str, Any], threads: int | None = None
) -> tuple[dict[str, Any], Any]:
    """The outputs by name and the ``(stats, items)`` record of ``method`` on the host."""
    import torch

    shapes = call.outputs(method, params)
    out = {k: torch.empty(shape, dtype=torch.complex64) for k, (shape, _) in shapes.items()}
    stats = torch.empty((len(_native.solver_stats()), call.shapes["dims"][0]), dtype=torch.float64)
    _native.solver_solve_into(
        method,
        call.shapes,
        data.numpy(),
        call.root().numpy(),
        [t.numpy() for t in out.values()],
        stats.numpy(),
        **{k: t.numpy() for k, t in call.others.items()},
        arrays=[t.numpy() for t in call.arrays.values()],
        params=params,
        threads=threads,
    )
    return _delivered(out, shapes), stats


def _delivered(out: dict[str, Any], shapes: dict[str, Any]) -> dict[str, Any]:
    """The core fills complex64; a real output is handed on as its real part."""
    return {k: t.real.clone() if shapes[k][1] else t for k, t in out.items()}


def solve_cuda(
    data: Any,
    *,
    method: str,
    call: Call,
    params: dict[str, Any],
    frame: tuple[int, int],
    threads: int | None = None,
) -> tuple[dict[str, Any], Any]:
    """The same on the device, over one workspace from torch's allocator."""
    import torch

    from spectramr_io import gpu

    gpu.init()
    dev = data.device
    shapes = call.outputs(method, params)
    out = {
        k: torch.empty(shape, dtype=torch.complex64, device=dev) for k, (shape, _) in shapes.items()
    }
    items = call.shapes["dims"][0]
    stats = torch.empty((len(_native.solver_stats()), items), dtype=torch.float64, device=dev)
    held = {
        "adjoint" if call.adjoint else "kspace": data,
        "mask": call.root(),
        "stats": stats,
        **call.others,
    }
    ptrs: dict[str, Any] = {k: t.data_ptr() for k, t in held.items()}
    ptrs |= {
        k: [t.data_ptr() for t in v.values()]
        for k, v in (("outputs", out), ("arrays", call.arrays))
    }
    host = call.host_mask
    need = _native.gpu_solver_workspace(frame[0], method, call.shapes, ptrs, host, params)
    # Freed after the enqueue: torch's allocator reuses it in stream order.
    work = torch.empty(need + 255, dtype=torch.uint8, device=dev)
    base = -(-work.data_ptr() // 256) * 256
    _native.gpu_solver_solve(frame, method, call.shapes, ptrs, (base, need), host, params)
    return _delivered(out, shapes), stats
