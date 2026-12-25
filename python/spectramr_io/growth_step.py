"""Explicit steps of the growth PDE: a torch loop on the CPU, CUDA kernels on the device, with one
float32 operation order. The kernels are in ``backend/cuda/patient/growth.cu``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from spectramr_io import dispatch

__all__ = ["Step", "advance", "advance_torch"]

#: The op's row in ``coverage.TENSOR_OPS``.
GROW = "patient_twin:grow"


@dataclass(frozen=True)
class Step:
    """``n`` steps of ``dt`` days. Under treatment (``kill``) growth and kill are solved exactly,
    ``u gain / (1 + crowding u)``. Each step is followed by ``zsteps`` of diffusion through z.
    ``rho`` is a number or a field; the rate is ``rho + rho_u u`` when ``rho_u`` is given."""

    n: int
    dt: float
    rho: Any
    kill: bool
    gain: float
    crowding: float
    zsteps: int
    rho_u: Any = None


def advance_torch(u: Any, faces: tuple[Any, Any, Any], s: Step) -> Any:
    """``s.n`` steps in torch operations on the device of ``u``."""
    import torch

    dy, dx, dz = faces
    for _ in range(s.n):
        fy = dy * (u[..., 1:, :] - u[..., :-1, :])
        fx = dx * (u[..., 1:] - u[..., :-1])
        rate = s.rho if s.rho_u is None else s.rho + s.rho_u * u
        du = torch.zeros_like(u) if s.kill else rate * u * (1 - u)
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
    return dispatch.op(GROW, u, faces=faces, step=s)
