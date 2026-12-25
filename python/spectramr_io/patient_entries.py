"""The entries of the ``patient_twin:*`` ops of ``coverage.TENSOR_OPS``: sampling a drawn patient
onto a grid (``patient/render.rs`` and ``patient.cu``) and the growth steps (``growth.cu``)."""

from __future__ import annotations

from typing import Any

from spectramr_io import _native
from spectramr_io.growth_step import Step, advance_torch

__all__ = ["grow_cpu", "grow_cuda", "render_cpu", "render_cuda"]


def _grid(built: dict) -> tuple[Any, ...]:
    return built["cells"], built["step"], built["origin"], built["z"]


def render_cpu(maps: Any, labels: Any, *, built: dict) -> None:
    """Writes ``maps`` ``(6, h, w)`` and ``labels`` ``(h, w)`` of the patient ``built``."""
    _native.patient_render_cpu(
        built["rows"], built["warp"].tolist(), built["table"], *_grid(built),
        maps.reshape(-1).numpy(), labels.reshape(-1).numpy(),
    )  # fmt: skip


def render_cuda(maps: Any, labels: Any, *, built: dict, frame: tuple[int, int]) -> None:
    import torch

    from spectramr_io import gpu

    gpu.init()
    rows, table = (torch.from_numpy(built[k]).to(maps.device) for k in ("rows", "table"))
    _native.gpu_patient_render(
        *frame, rows, built["warp"].tolist(), table, *_grid(built), maps, labels
    )


def grow_cpu(u: Any, *, faces: tuple[Any, Any, Any], step: Step) -> Any:
    return advance_torch(u, faces, step)


def grow_cuda(u: Any, *, faces: tuple[Any, Any, Any], step: Step, frame: tuple[int, int]) -> Any:
    import torch

    from spectramr_io import gpu

    # The kernel takes one rate; fields run in torch on the device.
    if isinstance(step.rho, torch.Tensor) or step.rho_u is not None:
        return advance_torch(u, faces, step)
    gpu.init()
    dy, dx, dz = (None if f is None else f.contiguous() for f in faces)
    out = u.clone(memory_format=torch.contiguous_format)
    dims = (1, *u.shape) if u.ndim == 2 else tuple(u.shape)
    s = step
    _native.gpu_patient_growth(
        *frame, out, torch.empty_like(out), dy, dx, dz, dims,
        s.n, s.dt, s.rho, s.kill, s.gain, s.crowding, s.zsteps,
    )  # fmt: skip
    return out
