"""The first-level general linear model, ordinary or with AR(1) prewhitening.

The AR(1) coefficient of each voxel is the one under which the expected lag 1 over lag 0 product of
the least-squares residuals equals the observed one: the bias correction of Worsley et al.
(NeuroImage 15, 2002) with the whole AR(1) covariance instead of its first lag. The model is then
whitened with that coefficient and fitted again.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.fmri.design import Design
from spectramr_io.fmri.thresholds import p_to_z, t_to_p

__all__ = ["Contrast", "GLMFit", "fit_glm"]

_NOISE = ("ar1", "ols")
_RHO = 0.99
_CHUNK = 65536  # voxels solved at once


@dataclass(frozen=True)
class Contrast:
    """Maps of one contrast, zero (``p`` one) where the fit has no residual variance or outside the
    mask. ``p`` is two-sided and ``z`` the normal deviate of the same tail, with the sign of ``t``."""

    effect: Any
    variance: Any
    t: Any
    z: Any
    p: Any
    dof: int


@dataclass(frozen=True)
class GLMFit:
    """``beta (..., P)``, the residual variance ``sigma2`` and the AR(1) coefficient ``rho``."""

    beta: Any
    sigma2: Any
    rho: Any
    names: tuple[str, ...]
    dof: int
    grams: tuple[Any, Any, Any]

    def _weights(self, weights: Any) -> Any:
        import torch

        if isinstance(weights, Mapping):
            unknown = [k for k in weights if k not in self.names]
            if unknown:
                raise ValueError(f"unknown columns {unknown}; known: {list(self.names)}")
            weights = [weights.get(name, 0.0) for name in self.names]
        c = torch.as_tensor(weights, dtype=torch.float64, device=self.beta.device)
        if c.shape != (len(self.names),) or not bool(c.any()) or not bool(c.isfinite().all()):
            raise ValueError(f"a contrast needs {len(self.names)} finite weights, not all zero")
        return c

    def contrast(self, weights: Mapping[str, float] | Any) -> Contrast:
        """The effect, its variance and the statistics of ``weights``: a mapping of column name to
        weight, or one number per column."""
        import torch

        c = self._weights(weights)
        rho = self.rho.reshape(-1)
        spread = torch.empty_like(rho)
        for i in range(0, rho.numel(), _CHUNK):
            chol = _cholesky(self.grams, rho[i : i + _CHUNK])
            rhs = c.expand(len(chol), -1)[..., None]
            half = torch.linalg.solve_triangular(chol, rhs, upper=False)
            spread[i : i + _CHUNK] = half[..., 0].square().sum(-1)
        effect = (self.beta * c).sum(-1)
        variance = self.sigma2 * spread.reshape(self.rho.shape)
        t = torch.where(variance > 0, effect / variance.sqrt(), 0.0)
        p = t_to_p(t, self.dof)
        return Contrast(effect, variance, t, p_to_z(p, t), p, self.dof)


def _cholesky(grams: tuple[Any, Any, Any], rho: Any) -> Any:
    """The Cholesky factor of ``X*' X*`` of the whitened design, one per ``rho``."""
    import torch

    r = rho[:, None, None]
    a0, a1, a2 = grams
    return torch.linalg.cholesky(a0 - r * a1 + r**2 * a2)


def _ratio_curve(x: Any, pinv: Any) -> tuple[Any, Any]:
    """``(ratio, rho)``: the expected lag 1 over lag 0 product of the residuals of AR(1) noise."""
    import torch

    n = x.shape[0]
    eye = torch.eye(n, dtype=x.dtype, device=x.device)
    former = eye - x @ pinv  # residual-forming matrix
    ahead = torch.cat([former[1:], former.new_zeros((1, n))])
    at = torch.arange(n, device=x.device)
    lag = (at[:, None] - at).abs().reshape(-1)
    rho = torch.linspace(-_RHO, _RHO, 397, dtype=x.dtype, device=x.device)
    powers = rho[:, None] ** at
    expected = []
    for product in (former, former @ ahead):  # tr(R V) and tr(R L R V), L the shift by one
        by_lag = x.new_zeros(n).index_add_(0, lag, product.reshape(-1))
        expected.append(powers @ by_lag)
    return expected[1] / expected[0], rho


def _estimate_rho(curve: tuple[Any, Any], residuals: Any) -> Any:
    """The AR(1) coefficient whose expected ratio is that of each row of ``residuals (V, T)``."""
    import torch

    ratio, rho = curve
    lag0 = residuals.square().sum(-1)
    lag1 = (residuals[:, 1:] * residuals[:, :-1]).sum(-1)
    seen = torch.where(lag0 > 0, lag1 / lag0, 0.0).contiguous()
    k = torch.searchsorted(ratio.contiguous(), seen).clamp(1, len(ratio) - 1)
    w = ((seen - ratio[k - 1]) / (ratio[k] - ratio[k - 1])).clamp(0, 1)
    return torch.where(lag0 > 0, rho[k - 1] + w * (rho[k] - rho[k - 1]), 0.0)


def fit_glm(
    series: Any,
    design: Design | Any,
    *,
    noise: str = "ar1",
    mask: Any = None,
) -> GLMFit:
    """Fit ``design`` to every voxel of ``series (..., T)`` inside ``mask (...)``. ``noise`` is
    ``"ar1"`` (prewhitened) or ``"ols"``. Every map is float64."""
    import torch

    if noise not in _NOISE:
        raise ValueError(f"unknown noise {noise!r}; known: {list(_NOISE)}")
    if not series.is_floating_point():
        raise ValueError("series must be a real floating-point tensor (..., T)")
    if isinstance(design, Design):
        matrix, names = design.matrix, design.names
    else:
        matrix = np.asarray(design, dtype=np.float64)
        names = tuple(f"column{i}" for i in range(matrix.shape[-1]))
    n = series.shape[-1]
    if matrix.ndim != 2 or len(matrix) != n or not np.isfinite(matrix).all():
        raise ValueError(f"the design must be a finite ({n}, P) matrix")
    p = matrix.shape[1]
    if n - p < 1 or np.linalg.matrix_rank(matrix) < p:
        raise ValueError(f"the design of {p} columns and {n} volumes is rank deficient")
    space = series.shape[:-1]
    y = series.reshape(-1, n)
    if mask is None:
        rows = torch.arange(len(y), device=series.device)
    else:
        if mask.dtype != torch.bool or mask.shape != space:
            raise ValueError(f"mask must be boolean of shape {tuple(space)}")
        rows = mask.reshape(-1).nonzero()[:, 0]
    x = torch.as_tensor(matrix, dtype=torch.float64, device=series.device)
    pinv = torch.linalg.pinv(x)
    grams = (x.T @ x, x[1:].T @ x[:-1] + x[:-1].T @ x[1:], x[1:-1].T @ x[1:-1])
    curve = None
    if noise == "ar1":
        curve = _ratio_curve(x, pinv)
        if not bool((curve[0].diff() > 0).all()):
            raise ValueError(
                "this design leaves too little to estimate AR(1) from; use noise='ols'"
            )
    beta = x.new_zeros((len(y), p))
    sigma2, rhos = x.new_zeros(len(y)), x.new_zeros(len(y))
    for i in range(0, len(rows), _CHUNK):
        at = rows[i : i + _CHUNK]
        data = y[at].to(torch.float64)
        first = data @ pinv.T
        residuals = data - first @ x.T
        rho = data.new_zeros(len(data))
        if curve is not None:
            rho = _estimate_rho(curve, residuals)
        r = rho[:, None]
        # X*' y* of the whitened model, without forming a design per voxel.
        moment = data @ x - r * (data[:, 1:] @ x[:-1] + data[:, :-1] @ x[1:])
        moment = moment + r**2 * (data[:, 1:-1] @ x[1:-1])
        fit = torch.cholesky_solve(moment[..., None], _cholesky(grams, rho))[..., 0]
        e = data - fit @ x.T
        rss = (1 - rho**2) * e[:, 0] ** 2 + (e[:, 1:] - r * e[:, :-1]).square().sum(-1)
        # A course the design explains to rounding has no variance to test against.
        tiny = 1e-24 * data.square().sum(-1)
        beta[at], rhos[at] = fit, rho
        sigma2[at] = torch.where(rss > tiny, rss / (n - p), 0.0)
    return GLMFit(
        beta.reshape(*space, p),
        sigma2.reshape(space),
        rhos.reshape(space),
        tuple(names),
        n - p,
        grams,
    )
