"""numpy's linear percentile of a whole tensor, on the tensor's device: ``percentile(x, ps)``.

``percentile`` is the ``select:percentile`` row of ``coverage.TENSOR_OPS``: ``np.percentile(x,
tuple(ps))`` over the flattened ``x`` (float32 or float64) with numpy's default ``method="linear"``
(Hyndman-Fan type 7), as ``RescaleIntensity`` calls it, returned as a float64 tensor of
``len(ps)`` on ``x``'s device. Both entries take numpy's ranks and weights from one owner
(``kernels/select/quantile.rs``): the rank ``(n - 1) * p / 100`` in float64 (so float32 data
still gets float64 ranks), the order statistics at its floor and floor + 1 (both ``n - 1`` at or
above the last rank, weight ``rank + 1``), and numpy's ``_lerp``: the difference in the data dtype,
then ``a + diff * g`` below ``g = 0.5`` and ``b - diff * (1 - g)`` from it, in float64. Any NaN
makes every result NaN. The two entries are bitwise equal, except that when ``-0.0`` and ``0.0``
tie at a selected rank either sign may be returned (numpy leaves it unspecified too).

torch's rank rule (``quantile_rank_rule``, ``robust_quantile``) plays no part: it decides how
``torch.quantile`` ranks in float32 or float64 per torch version, and numpy's rule is fixed. For the
same reason the CUDA entry does not call ``torch.quantile`` (which also refuses more than 2^24
elements).

CPU: the native ``percentile_numpy`` on a zero-copy view. CUDA: a torch sort on the caller's
stream, the plan's order statistics read as 0-d views and the interpolation as separate torch ops
(no contraction), with no host synchronisation.
"""

from __future__ import annotations

from collections.abc import Iterable, MutableMapping
from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import resolved

PERCENTILE = "select:percentile"


def percentile(
    x: Any, percentiles: Iterable[float], *, provenance: MutableMapping[str, Any] | None = None
) -> Any:
    """``np.percentile(x, tuple(percentiles))`` as a float64 tensor on ``x``'s device."""
    import torch

    from spectramr_io import dispatch

    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{PERCENTILE}: expected a tensor, got {type(x).__name__}")
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{PERCENTILE}: x must be float32 or float64, got {x.dtype}")
    ps = tuple(float(p) for p in percentiles)
    return dispatch.op(PERCENTILE, x.reshape(-1), percentiles=ps, provenance=provenance)


def percentile_cpu(x: Any, *, percentiles: tuple[float, ...]) -> Any:
    import torch

    got = _native.percentile_numpy(resolved(x.contiguous()).numpy(), list(percentiles))
    return torch.tensor(got, dtype=torch.float64)


def sorted_lerp(x: Any, percentiles: tuple[float, ...]) -> Any:
    """The CUDA entry's arithmetic on any device: sort, gather the plan's order statistics,
    interpolate as numpy's ``_lerp``. The plan is computed from ``x.numel()`` on the host."""
    import torch

    plan = _native.percentile_plan(x.numel(), list(percentiles))
    if not plan:
        return torch.empty(0, dtype=torch.float64, device=x.device)
    s = torch.sort(x).values
    out = []
    for prev, nxt, g in plan:
        a, b = s[prev], s[nxt]
        diff = (b - a).double()
        out.append(b.double() - diff * (1.0 - g) if g >= 0.5 else a.double() + diff * g)
    res = out[0].reshape(1) if len(out) == 1 else torch.stack(out)
    # A sort puts every NaN at one end (which end depends on its sign bit), so the ends answer
    # "any NaN" without another pass over x.
    return torch.where(s[0].isnan() | s[-1].isnan(), float("nan"), res)


def percentile_cuda(x: Any, *, percentiles: tuple[float, ...], frame: tuple[int, int]) -> Any:
    del frame  # torch's ops run on the caller's current stream
    return sorted_lerp(x, percentiles)
