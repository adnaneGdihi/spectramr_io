"""Explicit steps of the growth PDE: a torch loop on the CPU, a CUDA kernel on the device, with one
float32 operation order. The kernel is ``backend/cuda/patient/growth.cu``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr_io import _native, dispatch

__all__ = ["Step", "advance", "advance_torch"]


@dataclass(frozen=True)
class Step:
    """``n`` steps of ``dt`` days. Under treatment (``kill``) growth and kill are solved exactly,
    ``u gain / (1 + crowding u)``. Each step is followed by ``zsteps`` of diffusion through z."""

    n: int
    dt: float
    rho: float
    kill: bool
    gain: float
    crowding: float
    zsteps: int


def advance_torch(u: Any, faces: tuple[Any, Any, Any], s: Step) -> Any:
    """``s.n`` steps in torch operations on the device of ``u``."""
    import torch

    dy, dx, dz = faces
    for _ in range(s.n):
        fy = dy * (u[..., 1:, :] - u[..., :-1, :])
        fx = dx * (u[..., 1:] - u[..., :-1])
        du = torch.zeros_like(u) if s.kill else s.rho * u * (1 - u)
        du[..., :-1, :] += fy
        du[..., 1:, :] -= fy
        du[..., :-1] += fx
        du[..., 1:] -= fx
        u = u + s.dt * du
        if s.kill:
            u = u * s.gain / (1 + s.crowding * u)
        for _ in range(s.zsteps):
            fz = dz * (u[1:] - u[:-1])
            du = torch.zeros_like(u)
            du[:-1] += fz
            du[1:] -= fz
            u = u + s.dt / s.zsteps * du
    return u


def advance(u: Any, faces: tuple[Any, Any, Any], s: Step) -> Any:
    """``u`` after ``s``. ``faces`` are the face coefficients ``D / h^2`` along y, x and z (``None``
    for one slice). A CUDA ``u`` runs in the kernel; ``u`` is left as it was."""
    if s.n == 0:
        return u
    if u.device.type != "cuda":
        return advance_torch(u, faces, s)
    import torch

    from spectramr_io import gpu

    if not gpu.available():
        raise NotImplementedError(
            "tumour growth on a CUDA device needs a spectramr_io built with --features cuda"
        )
    gpu.init()
    dy, dx, dz = (None if f is None else f.contiguous() for f in faces)
    out = u.clone(memory_format=torch.contiguous_format)
    dims = (1, *u.shape) if u.ndim == 2 else tuple(u.shape)
    _native.gpu_patient_growth(
        *dispatch.frame(u.device), out, torch.empty_like(out), dy, dx, dz, dims,
        s.n, s.dt, s.rho, s.kill, s.gain, s.crowding, s.zsteps,
    )  # fmt: skip
    return out
