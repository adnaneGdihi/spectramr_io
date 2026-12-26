"""Which of T1, T2 and density a set of protocols determines: the rank of the signal's Jacobian
at white and grey matter."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from spectramr_io.contrast_signal import Contrast, as_contrast, signal
from spectramr_io.measured_labels import class_values
from spectramr_io.pulseq import PulseqSequence

__all__ = ["determinable"]

PARAMS = ("t1_ms", "t2_ms", "pd")
#: A change of ln T below this share of the signal, or a singular value below it, determines nothing.
_TOL = 1e-3
#: Largest b value of a readout that is not diffusion weighted, s/mm^2 (crushers, the readout).
_B_PLAIN = 5.0


def signals(protocols: Sequence[Contrast], t1: Any, t2: Any, sigma: Any) -> Any:
    """``(contrast, *shape)`` signal per unit density over the noise."""
    import torch

    zero = torch.zeros_like(t1)
    return torch.stack([signal(c, t1, t2, zero) / sigma[i] for i, c in enumerate(protocols)])


def jacobian(protocols: Sequence[Contrast], t: dict, free: Sequence[str], sigma: Any) -> Any:
    """``d signal / d ln T`` of each free time, ``(len(free), contrast, *shape)``."""
    import torch

    out = []
    for name in free:
        step = 1e-5
        moved = [
            signals(protocols, **{"t1": t["t1_ms"], "t2": t["t2_ms"]} | {name[:2]: t[name] * f},
                     sigma=sigma)
            for f in (math.exp(step), math.exp(-step))
        ]  # fmt: skip
        out.append((moved[0] - moved[1]) / (2.0 * step))
    return torch.stack(out) if out else sigma.new_empty((0, len(protocols), *t["t1_ms"].shape))


def _rank_test(protocols: Sequence[Contrast], field_t: float, free: Sequence[str]) -> dict:
    """For each of ``free``: whether these protocols determine it when the other free ones are
    unknown too, at white and at grey matter."""
    import torch

    found = dict.fromkeys(free, True)
    for tissue in ("white_matter", "cortical_grey"):
        value = class_values(tissue, field_t)
        t = {n: torch.tensor(value[n[:2]], dtype=torch.float64) for n in PARAMS[:2]}
        sigma = torch.ones(len(protocols), dtype=torch.float64)
        base = signals(protocols, t["t1_ms"], t["t2_ms"], sigma)
        times = [n for n in free if n != "pd"]
        columns = list(jacobian(protocols, t, times, sigma))
        columns += [base] if "pd" in free else []
        jac = torch.stack(columns, dim=1)
        length = jac.norm(dim=0)
        seen = length > _TOL * base.norm()
        jac = torch.where(seen, jac / torch.where(seen, length, 1.0), 0.0)
        _, sv, vh = torch.linalg.svd(jac, full_matrices=True)
        kept = torch.zeros(len(free), dtype=torch.bool)
        kept[: len(sv)] = sv > _TOL * sv.max().clamp_min(1e-30)
        null = vh[~kept]
        names = times + (["pd"] if "pd" in free else [])
        for i, name in enumerate(names):
            found[name] &= bool(seen[i]) and float(null[:, i].norm()) < _TOL**0.5
    return found


def determinable(
    contrasts: Sequence[Contrast | PulseqSequence], field_t: float, assume: Sequence[str] = ()
) -> dict[str, bool]:
    """Which of ``t1_ms``, ``t2_ms`` and ``pd`` these protocols determine, with those of
    ``assume`` taken as known (an assumed one is ``False``: it is not determined)."""
    protocols = [as_contrast(c, field_t, 5.0) for c in contrasts]
    if unknown := set(assume) - set(PARAMS[:2]):
        raise ValueError(f"only t1_ms and t2_ms can be assumed, got {sorted(unknown)}")
    if not protocols or any(c.b_value > _B_PLAIN for c in protocols):
        raise ValueError("the fit takes one or more contrasts, none of them diffusion weighted")
    free = [n for n in PARAMS if n not in assume]
    return dict.fromkeys(PARAMS, False) | _rank_test(protocols, field_t, free)
