"""The search of ``measured_fit``: a dictionary match in bands of the first fitted time, refined by
damped Gauss-Newton on ln T with the density projected out."""

from __future__ import annotations

import math
from typing import Any

from spectramr_io import solvers
from spectramr_io.measured_identify import PARAMS, signals

__all__ = ["solve_times"]

_GRID, _STEPS = 96, 40
#: Starting bands of the first fitted time. A second solution within ``_TIE`` of the best misfit
#: (squared noise units) whose times differ by ``_APART`` in ln T makes a voxel ambiguous.
_STARTS = 6
_TIE = 9.0
_APART = 0.02


def _match(
    protocols: list, y: Any, sigma: Any, start: dict, free: list, limits: dict, band: int
) -> dict:
    """The best grid point of the free times of every voxel, by ``mrf_match``, with the first of
    them in band ``band``."""
    import torch

    def axis(n: str) -> Any:
        low, high = (math.log10(v) for v in limits[n])
        if n == free[0]:
            width = (high - low) / _STARTS
            low, high = low + band * width, low + (band + 1) * width
        points = _GRID // _STARTS if n == free[0] else _GRID
        return torch.logspace(low, high, points, dtype=torch.float64, device=y.device)

    axes = {n: axis(n) if n in free else start[n][None] for n in PARAMS[:2]}
    t1, t2 = (g.flatten() for g in torch.meshgrid(axes["t1_ms"], axes["t2_ms"], indexing="ij"))
    keep = t2 <= t1 if len(free) == 2 else torch.ones_like(t1, dtype=torch.bool)
    t1, t2 = t1[keep], t2[keep]
    atoms = signals(protocols, t1, t2, sigma).T
    keep = atoms.norm(dim=1) > 0
    table = torch.stack([t1, t2], dim=1)[keep].float()
    out = solvers.solve(
        "mrf_match",
        y.float().to(torch.complex64),
        arrays={"dictionary": atoms[keep].to(torch.complex64), "table": table},
    )
    best = out.outputs["parameters"].double()
    return {"t1_ms": best[0], "t2_ms": best[1]}


def solve_times(
    protocols: list, y: Any, sigma: Any, start: dict, free: list, limits: dict
) -> tuple[dict, Any]:
    """``(times, ambiguous)``: the best of the refined starts, and whether another start ended
    elsewhere with as good a misfit."""
    import torch

    middle = {n: start[n].median() for n in start}
    found = []
    for band in range(_STARTS):
        best = _match(protocols, y, sigma, middle, free, limits, band)
        t = {n: best[n] if n in free else start[n] for n in start}
        t = _refine(protocols, y, sigma, t, free, limits)
        d = signals(protocols, t["t1_ms"], t["t2_ms"], sigma)
        rho = (d * y).sum(0) / (d * d).sum(0).clamp_min(1e-30)
        found.append((t, ((y - rho.clamp_min(0) * d) ** 2).sum(0)))
    cost = torch.stack([c for _, c in found])
    low, pick = cost.min(0)
    all_t = {n: torch.stack([t[n] for t, _ in found]) for n in start}
    t = {n: all_t[n].gather(0, pick[None])[0] for n in start}
    apart = sum((all_t[n] / t[n]).log().abs() > _APART for n in free) > 0
    return t, (apart & (cost <= low + _TIE)).any(0)


def _refine(protocols: list, y: Any, sigma: Any, t: dict, free: list, limits: dict) -> dict:
    """Damped Gauss-Newton on ln T with the density projected out; no host synchronisation."""
    import torch

    k = len(free)
    if not k:
        return t

    def residual(values: dict) -> Any:
        d = signals(protocols, values["t1_ms"], values["t2_ms"], sigma)
        rho = (d * y).sum(0) / (d * d).sum(0).clamp_min(1e-30)
        return y - rho * d

    def moved(values: dict, step: Any) -> dict:
        out = dict(values)
        for i, n in enumerate(free):
            out[n] = (values[n] * torch.exp(step[..., i])).clamp(*limits[n])
        return out

    eye = torch.eye(k, dtype=y.dtype, device=y.device)
    damping = torch.full(y.shape[1:], 1e-2, dtype=y.dtype, device=y.device)
    r = residual(t)
    cost = (r * r).sum(0)
    for _ in range(_STEPS):
        jac = []
        for i in range(k):
            h = torch.zeros((*y.shape[1:], k), dtype=y.dtype, device=y.device)
            h[..., i] = 1e-6
            jac.append((residual(moved(t, h)) - r) / 1e-6)
        jac = torch.stack(jac, dim=-1).movedim(0, -2)
        normal = jac.mT @ jac
        grad = (jac.mT @ r.movedim(0, -1)[..., None])[..., 0]
        scale = torch.diagonal(normal, dim1=-2, dim2=-1) + 1e-12
        matrix = normal + (damping[..., None] * scale)[..., None] * eye
        step = -torch.linalg.solve_ex(matrix, grad[..., None])[0][..., 0]
        step = torch.nan_to_num(step).clamp(-1.0, 1.0)
        trial = moved(t, step)
        r_new = residual(trial)
        cost_new = (r_new * r_new).sum(0)
        better = cost_new < cost
        t = {n: torch.where(better, trial[n], t[n]) for n in t}
        r = torch.where(better, r_new, r)
        cost = torch.where(better, cost_new, cost)
        damping = torch.where(better, damping * 0.3, damping * 8.0).clamp(1e-7, 1e7)
    return t
