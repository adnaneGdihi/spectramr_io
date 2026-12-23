"""Noise amplification by pseudo replicas (Robson 2008) for any linear method of ``solve``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr_io.solvers.api import solve, solver_meta


def pseudo_replica(
    name: str,
    kspace: Any,
    *,
    mask: Any = None,
    maps: Any = None,
    weights: Any = None,
    arrays: Mapping[str, Any] | None = None,
    replicas: int = 128,
    seed: int = 0,
    covariance: Any = None,
    batch: int = 16,
    threads: int | None = None,
    **params: Any,
) -> dict[str, Any]:
    """The noise of ``name``'s image for one problem, ``kspace (C, H, W)`` or ``(C, M)``.

    ``replicas`` draws of complex noise of covariance ``covariance (C, C)`` (identity) are
    reconstructed, ``batch`` at a time; ``kspace`` gives the shape and the device only. Returns
    ``noise``, the standard deviation of each pixel, and for a mask ``gfactor = noise /
    (noise_full sqrt(R))`` with the full mask's replicas and ``R`` = samples over acquired ones,
    0 where the fully sampled noise is 0. The draws are torch's CPU generator's, so they are the
    same on every device. With ``n`` replicas the estimates spread, relative to their value, by
    about ``1 / (2 sqrt(n - 1))`` for ``noise`` and ``1 / sqrt(2 n)`` for ``gfactor``, returned as
    ``noise_spread`` and ``gfactor_spread``.

    The method must be linear in the data. The result is of the method as called: a penalty lowers
    it, so pass ``mu=0`` for SENSE's own g-factor (``cg_sense`` defaults to 0.01).
    """
    import torch

    meta = solver_meta(name)
    if not meta["linear"] or meta["input_domain"] != "kspace" or meta["coupled"]:
        raise ValueError(f"pseudo_replica: {name} is not a linear method over k-space")
    off_grid = meta["trajectory"] == "non_cartesian"
    if kspace.ndim != (2 if off_grid else 3):
        raise ValueError(f"pseudo_replica: one problem, got kspace {tuple(kspace.shape)}")
    if replicas < 2 or batch < 1:
        raise ValueError("pseudo_replica: replicas must be at least 2 and batch at least 1")
    coils, device = kspace.shape[0], kspace.device
    colour = None
    if covariance is not None:
        if covariance.shape != (coils, coils):
            raise ValueError(f"pseudo_replica: covariance must be ({coils}, {coils})")
        colour = torch.linalg.cholesky(covariance.to(torch.complex128).cpu()).to(torch.complex64)

    def noise_of(mask: Any) -> Any:
        generator = torch.Generator().manual_seed(seed)
        total = power = 0
        for start in range(0, replicas, batch):
            n = min(batch, replicas - start)
            draw = torch.randn((n, *kspace.shape), dtype=torch.complex64, generator=generator)
            if colour is not None:
                draw = (colour @ draw.flatten(2)).reshape(draw.shape)
            image = solve(
                name,
                draw.to(device),
                mask=mask,
                maps=maps,
                weights=weights,
                arrays=arrays,
                threads=threads,
                **params,
            ).image.to(torch.complex128)
            total = total + image.sum(0)
            power = power + image.abs().square().sum(0)
        return ((power - total.abs().square() / replicas) / (replicas - 1)).clamp_min(0).sqrt()

    noise = noise_of(mask)
    spread = 0.5 / (replicas - 1) ** 0.5
    out = {"noise": noise.float(), "replicas": replicas, "noise_spread": spread}
    if mask is None:
        return out
    full = noise_of(torch.ones_like(mask))
    reduction = mask.numel() / float(mask.sum())
    g = noise / (full * reduction**0.5)
    out["gfactor"] = torch.where(full > 0, g, torch.zeros_like(g)).float()
    out["gfactor_spread"] = (2 * replicas) ** -0.5
    out["reduction"] = reduction
    return out
