"""Tail probabilities of Student's t and Fisher's F, and thresholds that account for the number of voxels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

__all__ = ["Threshold", "bonferroni_threshold", "f_to_p", "fdr_threshold", "t_to_p", "t_to_z"]

_STEPS = 200  # terms of the continued fraction; it converges like sqrt(dof)
_TINY = 1e-300


def _fraction(a: float, b: float, x: Any) -> Any:
    """The continued fraction of the incomplete beta function (modified Lentz)."""
    import torch

    def guard(v: Any) -> Any:
        return torch.where(v.abs() < _TINY, _TINY, v)

    c = torch.ones_like(x)
    d = 1 / guard(1 - (a + b) * x / (a + 1))
    h = d
    for m in range(1, _STEPS + 1):
        for term in (
            m * (b - m) / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1 / guard(1 + term * x * d)
            c = guard(1 + term * x / c)
            h = h * d * c
    return h


def _beta(a: float, b: float, x: Any, rest: Any) -> Any:
    """The regularised incomplete beta ``I_x(a, b)``; ``rest`` is ``1 - x`` computed directly."""
    import torch

    norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = torch.exp(norm + torch.xlogy(a, x) + torch.xlogy(b, rest))
    direct = x < (a + 1) / (a + b + 2)
    out = torch.empty_like(front)
    out[direct] = front[direct] * _fraction(a, b, x[direct]) / a
    far = ~direct
    out[far] = 1 - front[far] * _fraction(b, a, rest[far]) / b
    return out


def t_to_p(t: Any, dof: int) -> Any:
    """The two-sided p value of ``t`` with ``dof`` degrees of freedom, float64."""
    if not dof >= 1:
        raise ValueError(f"dof must be at least 1, got {dof}")
    t2 = t.double().square()
    return _beta(dof / 2, 0.5, dof / (dof + t2), t2 / (dof + t2)).clamp(0, 1)


def f_to_p(f: Any, dof: tuple[int, int]) -> Any:
    """The upper tail of ``f`` with ``dof`` (numerator, denominator) degrees of freedom, float64."""
    over, under = dof
    if not min(dof) >= 1:
        raise ValueError(f"both degrees of freedom must be at least 1, got {dof}")
    scaled = over * f.double().clamp(min=0)
    total = under + scaled
    return _beta(under / 2, over / 2, under / total, scaled / total).clamp(0, 1)


def p_to_z(p: Any, t: Any) -> Any:
    """The standard normal deviate of the two-sided ``p`` with the sign of ``t``, float64."""
    import torch

    return -torch.special.ndtri((p / 2).clamp(min=_TINY)) * torch.sign(t.double())


def t_to_z(t: Any, dof: int) -> Any:
    """The standard normal deviate with the same tail probability as ``t``, float64."""
    return p_to_z(t_to_p(t, dof), t)


@dataclass(frozen=True)
class Threshold:
    """``significant`` voxels and the largest p value among them that the rule admits
    (``p_threshold``, 0 when none does)."""

    significant: Any
    p_threshold: float


def _tested(p: Any, level: float, mask: Any) -> Any:
    import torch

    if not 0 < level < 1:
        raise ValueError(f"the level must lie in (0, 1), got {level}")
    if mask is None:
        return p.reshape(-1)
    if mask.dtype != torch.bool or mask.shape != p.shape:
        raise ValueError(f"mask must be boolean of shape {tuple(p.shape)}")
    return p[mask]


def bonferroni_threshold(p: Any, alpha: float = 0.05, *, mask: Any = None) -> Threshold:
    """Family-wise error at most ``alpha`` over the voxels of ``mask``."""
    tested = _tested(p, alpha, mask)
    limit = alpha / max(tested.numel(), 1)
    keep = p <= limit
    return Threshold(keep if mask is None else keep & mask, limit)


def fdr_threshold(p: Any, q: float = 0.05, *, mask: Any = None) -> Threshold:
    """False discovery rate at most ``q`` over the voxels of ``mask`` (Benjamini and Hochberg,
    J R Stat Soc B 57, 1995; independent or positively dependent tests)."""
    import torch

    tested = _tested(p, q, mask).sort().values
    n = tested.numel()
    ranks = torch.arange(1, n + 1, device=p.device, dtype=torch.float64)
    passed = torch.where(tested <= q * ranks / n, tested, -1.0)
    limit = float(passed.max()) if n else -1.0
    keep = p <= limit
    return Threshold(keep if mask is None else keep & mask, max(limit, 0.0))
