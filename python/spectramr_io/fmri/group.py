"""The group model: the effects of many subjects, each with the variance of its first-level fit.

Subjects differ from each other by more than the noise of their own scans, so the variance of a
subject's effect is its first-level variance plus one between-subject variance per voxel. That one
is the Paule-Mandel estimate (J. Res. Natl. Bur. Stand. 87, 1982): the value at which the weighted
residual sum of squares equals its degrees of freedom, or 0 when even that is too much.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.fmri.design import Design
from spectramr_io.fmri.glm import (
    _CHUNK,
    Contrast,
    FContrast,
    GLMFit,
    contrast_rows,
    contrast_weights,
    design_columns,
    f_contrast,
    fit_glm,
    t_contrast,
    voxels,
)

__all__ = ["GroupFit", "fit_group"]

_STEPS = 200  # Newton steps; far from the root each doubles the estimate, so few are used


@dataclass(frozen=True)
class GroupFit:
    """``beta (..., P)``, its ``covariance (..., P, P)`` and the between-subject variance ``tau2``.
    All zero outside the mask and where a subject has no finite effect with a positive variance."""

    beta: Any
    covariance: Any
    tau2: Any
    names: tuple[str, ...]
    dof: int

    def contrast(self, weights: Any) -> Contrast:
        """As :meth:`GLMFit.contrast`."""
        c = contrast_weights(weights, self.names, self.beta.device)
        return t_contrast((self.beta * c).sum(-1), (self.covariance @ c * c).sum(-1), self.dof)

    def f_contrast(self, rows: Any) -> FContrast:
        """As :meth:`GLMFit.f_contrast`."""
        c = contrast_rows(rows, self.names, self.beta.device)
        return f_contrast(self.beta @ c.T, c @ self.covariance @ c.T, self.dof)


def _weighted(x: Any, y: Any, variance: Any) -> tuple[Any, Any, Any, Any]:
    """Weighted least squares per voxel: ``(beta, information, residual, weight)``."""
    import torch

    w = 1 / variance
    info = torch.einsum("vs,sp,sq->vpq", w, x, x)
    beta = torch.linalg.solve(info, ((w * y) @ x)[..., None])[..., 0]
    return beta, info, y - beta @ x.T, w


def _between(x: Any, y: Any, within: Any, dof: int) -> Any:
    """The Paule-Mandel variance. The weighted sum of squares is convex and falls with it, so
    Newton's steps from 0 rise to the root and never pass it."""
    import torch

    tau2 = y.new_zeros(len(y))
    for _ in range(_STEPS):
        _, _, r, w = _weighted(x, y, within + tau2[:, None])
        over = (w * r.square()).sum(-1) - dof
        step = torch.where(over > 1e-9 * dof, over / (w * r).square().sum(-1), 0.0)
        if not bool(step.any()):
            return tau2
        tau2 = tau2 + step
    raise ValueError(f"the between-subject variance did not converge in {_STEPS} steps")


def fit_group(
    effects: Any, variances: Any = None, *, design: Design | Any = None, mask: Any = None
) -> GroupFit | GLMFit:
    """Fit ``design (S, P)`` to ``effects (..., S)``, one map per subject on one common grid.

    Without a design the only column is ``mean``. ``variances (..., S)`` are those of the
    first-level contrasts; without them every subject counts alike and the fit is :func:`fit_glm`
    by least squares. ``t`` has ``S - P`` degrees of freedom, and the covariance is never scaled
    down where the subjects agree better than their own variances allow (Knapp and Hartung, Stat.
    Med. 22, 2003, with that restriction).
    """
    import torch

    n = effects.shape[-1]
    if design is None:
        design = Design(np.ones((n, 1)), ("mean",))
    if variances is None:
        return fit_glm(effects, design, noise="ols", mask=mask)
    matrix, names = design_columns(design, n)
    p = len(names)
    if variances.shape != effects.shape or variances.device != effects.device:
        raise ValueError("variances must match effects in shape and device")
    space = effects.shape[:-1]
    y, within = effects.reshape(-1, n).double(), variances.reshape(-1, n).double()
    usable = (y.isfinite() & within.isfinite() & (within > 0)).all(-1)
    usable &= voxels(mask, space, effects.device)
    rows = usable.nonzero()[:, 0]
    x = torch.as_tensor(matrix, dtype=torch.float64, device=effects.device)
    beta, tau2 = x.new_zeros((len(y), p)), x.new_zeros(len(y))
    covariance = x.new_zeros((len(y), p, p))
    for i in range(0, len(rows), _CHUNK):
        at = rows[i : i + _CHUNK]
        tau2[at] = between = _between(x, y[at], within[at], n - p)
        fit, info, r, w = _weighted(x, y[at], within[at] + between[:, None])
        scale = ((w * r.square()).sum(-1) / (n - p)).clamp(min=1)
        beta[at] = fit
        covariance[at] = torch.linalg.inv(info) * scale[:, None, None]
    shape = (*space, p)
    return GroupFit(
        beta.reshape(shape), covariance.reshape(*shape, p), tau2.reshape(space), names, n - p
    )
