"""How alike two images are at paired samples, and the slope of that with the second image's values.

A metric is made for the fixed samples ``(N,)`` and then called with each start's moving samples and
which of them count, both ``(B, N)``; it returns ``(value, slope)`` of shapes ``(B,)`` and ``(B, N)``.
The histogram is a matrix product, so its sum has one order on CUDA too; a float scatter-add would
not."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from spectramr_io.dispatch import exact_products

__all__ = ["BINS", "METRICS", "correlation", "mean_squares", "mutual_information"]

BINS = 32


def cubic_weights(f: Any) -> Any:
    """The weights ``(..., 4)`` of the uniform cubic B-spline on its four nearest knots, at the
    fraction ``f`` ``(..., 1)`` past the second."""
    import torch

    g = 1 - f
    middle = (4 - 6 * f * f + 3 * f**3, 4 - 6 * g * g + 3 * g**3)
    return torch.cat((g**3, *middle, f**3), -1) / 6


def _spline(x: Any, *, slope: bool = False) -> tuple[Any, ...]:
    """The four bins that ``x`` in [0, 1] falls on, its cubic B-spline weight on each, and the
    derivative of the weights with ``x`` on request: ``(..., 4)`` each."""
    import torch

    at = 1 + x * (BINS - 3)  # bins 0 to BINS - 1 hold every weight
    low = at.floor().clamp(max=BINS - 3)
    f = (at - low)[..., None]
    bins = low.long()[..., None] + torch.arange(-1, 3, device=x.device)
    weights = cubic_weights(f)
    if not slope:
        return bins, weights
    g = 1 - f
    turn = (3 * f * f / 2 - 2 * f, 2 * g - 3 * g * g / 2)
    return bins, weights, torch.cat((-g * g / 2, *turn, f * f / 2), -1) * (BINS - 3)


def _dense(bins: Any, weights: Any) -> Any:
    """The four weights placed on all bins: ``(..., BINS)``. No two share a bin."""
    return weights.new_zeros((*weights.shape[:-1], BINS)).scatter_(-1, bins, weights)


def mutual_information(fixed: Any) -> Callable[[Any, Any], tuple[Any, Any]]:
    """Mattes' mutual information in nats of values in [0, 1]; the contrasts may differ."""
    known = _dense(*_spline(fixed))

    def measure(moving: Any, inside: Any) -> tuple[Any, Any]:
        bins, weights, rate = _spline(moving, slope=True)
        with exact_products(moving):
            joint = _dense(bins, weights * inside[..., None]).transpose(1, 2) @ known
        total = joint.sum((1, 2), keepdim=True).clamp(min=1e-12)
        joint = joint / total
        apart = joint.sum(1, keepdim=True) * joint.sum(2, keepdim=True)
        ratio = ((joint + 1e-12) / (apart + 1e-12)).log()
        value = (joint * ratio).sum((1, 2))
        with exact_products(moving):  # (B, N, BINS)
            pull = known @ ((ratio - value[:, None, None]) / total).transpose(1, 2)
        return value, (pull.gather(-1, bins) * rate).sum(-1) * inside

    return measure


def mean_squares(fixed: Any) -> Callable[[Any, Any], tuple[Any, Any]]:
    """Minus the mean squared difference, for images of one contrast and one intensity scale."""

    def measure(moving: Any, inside: Any) -> tuple[Any, Any]:
        n = inside.sum(1, keepdim=True).clamp(min=1)
        d = (moving - fixed) * inside
        return -(d * d).sum(1) / n[:, 0], -2 * d / n

    return measure


def correlation(fixed: Any) -> Callable[[Any, Any], tuple[Any, Any]]:
    """Pearson's correlation, for images of one contrast: a gain or an offset between the two images
    leaves it alone. The sums are float64, whose rounding does not steer a search."""
    import torch

    fixed = fixed.double()

    def measure(moving: Any, inside: Any) -> tuple[Any, Any]:
        n = inside.sum(1, keepdim=True).clamp(min=1)

        def centred(x: Any) -> tuple[Any, Any]:
            """``x`` about its mean and its energy, infinite where ``x`` is constant but for rounding:
            the correlation and its slope are then 0."""
            raw = ((x * x) * inside).sum(1, keepdim=True)
            x = (x - (x * inside).sum(1, keepdim=True) / n) * inside
            energy = (x * x).sum(1, keepdim=True)
            return x, energy.masked_fill(energy <= 1e-12 * raw, torch.inf)

        (f, ff), (m, mm) = centred(fixed), centred(moving.double())
        scale = (ff * mm).sqrt()
        value = (f * m).sum(1, keepdim=True) / scale
        return value[:, 0], (f / scale - value * m / mm).to(moving.dtype)

    return measure


METRICS = {
    "mutual_information": mutual_information,
    "mean_squares": mean_squares,
    "correlation": correlation,
}
