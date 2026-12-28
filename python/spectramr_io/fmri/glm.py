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
from spectramr_io.fmri.thresholds import _TINY, f_to_p, p_to_z, t_to_p

__all__ = ["Contrast", "FContrast", "GLMFit", "fit_glm"]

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
class FContrast:
    """Maps of several contrasts tested together: ``f``, its upper tail ``p`` and the normal deviate
    ``z`` of that tail, negative where ``p`` exceeds one half. ``dof`` is (rows, residual). Zero
    (``p`` one) wherever a :class:`Contrast` is."""

    f: Any
    z: Any
    p: Any
    dof: tuple[int, int]


def contrast_weights(weights: Any, names: tuple[str, ...], device: Any) -> Any:
    """``weights``, a mapping of column name to weight or one number per column, as a vector."""
    import torch

    if isinstance(weights, Mapping):
        unknown = [k for k in weights if k not in names]
        if unknown:
            raise ValueError(f"unknown columns {unknown}; known: {list(names)}")
        weights = [weights.get(name, 0.0) for name in names]
    c = torch.as_tensor(weights, dtype=torch.float64, device=device)
    if c.shape != (len(names),) or not bool(c.any()) or not bool(c.isfinite().all()):
        raise ValueError(f"a contrast needs {len(names)} finite weights, not all zero")
    return c


def contrast_rows(rows: Any, names: tuple[str, ...], device: Any) -> Any:
    """The rows of an F contrast as a matrix of full row rank."""
    import torch

    c = torch.stack([contrast_weights(row, names, device) for row in rows])
    if int(torch.linalg.matrix_rank(c)) < len(c):
        raise ValueError(f"the {len(c)} rows of the F contrast are not independent")
    return c


def _t(effect: Any, variance: Any) -> Any:
    import torch

    return torch.where(variance > 0, effect / variance.sqrt(), 0.0)


def t_contrast(effect: Any, variance: Any, dof: int) -> Contrast:
    t = _t(effect, variance)
    p = t_to_p(t, dof)
    return Contrast(effect, variance, t, p_to_z(p, t), p, dof)


def f_contrast(effects: Any, covariance: Any, dof: int) -> FContrast:
    """F of ``effects (..., Q)`` under their ``covariance (..., Q, Q)``, zero where it is zero."""
    import torch

    q = effects.shape[-1]
    known = covariance.diagonal(dim1=-2, dim2=-1).amin(-1) > 0
    eye = torch.eye(q, dtype=covariance.dtype, device=covariance.device)
    safe = torch.where(known[..., None, None], covariance, eye)
    scaled = torch.linalg.solve(safe, effects[..., None])[..., 0]
    f = torch.where(known, (effects * scaled).sum(-1) / q, 0.0)
    p = f_to_p(f, (q, dof))
    z = torch.where(known, -torch.special.ndtri(p.clamp(min=_TINY, max=1 - 1e-16)), 0.0)
    return FContrast(f, z, p, (q, dof))


@dataclass(frozen=True)
class GLMFit:
    """``beta (..., P)``, the residual variance ``sigma2`` and the AR(1) coefficient ``rho``."""

    beta: Any
    sigma2: Any
    rho: Any
    names: tuple[str, ...]
    dof: int
    grams: tuple[Any, Any, Any]

    def _spread(self, rows: Any) -> Any:
        """``C (X*' X*)^-1 C'`` per voxel for the ``rows (Q, P)`` of ``C``: ``(..., Q, Q)``."""
        import torch

        rho, q = self.rho.reshape(-1), len(rows)
        if not bool(rho.any()):  # least squares: one factor serves every voxel
            rho = rho[:1]
        spread = rho.new_empty((rho.numel(), q, q))
        for i in range(0, rho.numel(), _CHUNK):
            chol = _cholesky(self.grams, rho[i : i + _CHUNK])
            half = torch.linalg.solve_triangular(
                chol, rows.T.expand(len(chol), -1, -1), upper=False
            )
            spread[i : i + _CHUNK] = half.mT @ half
        return spread.expand(self.rho.numel(), q, q).reshape(*self.rho.shape, q, q)

    def contrast(self, weights: Mapping[str, float] | Any) -> Contrast:
        """The effect, its variance and the statistics of ``weights``: a mapping of column name to
        weight, or one number per column."""
        effect, variance, _ = self.statistic(weights)
        return t_contrast(effect, variance, self.dof)

    def statistic(self, weights: Mapping[str, float] | Any) -> tuple[Any, Any, Any]:
        """The effect, its variance and ``t`` of :meth:`contrast` without the tail probabilities,
        which take most of its time."""
        c = contrast_weights(weights, self.names, self.beta.device)
        variance = self.sigma2 * self._spread(c[None])[..., 0, 0]
        effect = (self.beta * c).sum(-1)
        return effect, variance, _t(effect, variance)

    def f_contrast(self, rows: Any) -> FContrast:
        """Whether any of ``rows``, each as :meth:`contrast` takes it, differs from zero."""
        c = contrast_rows(rows, self.names, self.beta.device)
        covariance = self.sigma2[..., None, None] * self._spread(c)
        return f_contrast(self.beta @ c.T, covariance, self.dof)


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


def design_columns(design: Design | Any, n: int) -> tuple[np.ndarray, tuple[str, ...]]:
    """The matrix ``(n, P)`` of ``design`` and its column names, refused if it cannot be fitted."""
    if isinstance(design, Design):
        matrix, names = design.matrix, tuple(design.names)
    else:
        matrix = np.asarray(design, dtype=np.float64)
        names = tuple(f"column{i}" for i in range(matrix.shape[-1]))
    if matrix.ndim != 2 or len(matrix) != n or not np.isfinite(matrix).all():
        raise ValueError(f"the design must be a finite ({n}, P) matrix")
    if n <= len(names) or np.linalg.matrix_rank(matrix) < len(names):
        raise ValueError(f"the design of {len(names)} columns and {n} rows is rank deficient")
    return matrix, names


def voxels(mask: Any, space: Any, device: Any) -> Any:
    """``mask`` as a flat boolean vector over the voxels of ``space``; all of them without one."""
    import torch

    if mask is None:
        return torch.ones(space, dtype=torch.bool, device=device).reshape(-1)
    if mask.dtype != torch.bool or mask.shape != space:
        raise ValueError(f"mask must be boolean of shape {tuple(space)}")
    return mask.reshape(-1)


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
    n = series.shape[-1]
    matrix, names = design_columns(design, n)
    p = len(names)
    space = series.shape[:-1]
    y = series.reshape(-1, n)
    rows = voxels(mask, space, series.device).nonzero()[:, 0]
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
        names,
        n - p,
        grams,
    )
