"""Amounts from a decay by linear least squares on the pools of its own sequence, for ``edited_spectra`` and ``deuterium``. SIMULATED.

The amounts are real and the lines known, so a fit is a small system of normal equations. A field that is not flat over the voxel
widens the lines of the scan but not those of the fit, whose amounts then come out low."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from spectramr_io.dispatch import exact_products
from spectramr_io.spectroscopy_engine import Pool, Readout, pools_decay

__all__ = ["one_signal", "pool_columns", "real_amounts"]


def pool_columns(
    sequence: Readout, pools: Sequence[Pool], groups: Sequence[Callable[[str], bool]], t_s: Any
) -> Any:
    """``(sample, group)`` complex: the decay of the pools that each of ``groups`` chooses by name, as wide and as strong as ``sequence`` makes them."""
    import torch

    # ``pools_decay`` is for a cell of unit weight; the pulse at its nominal angle gives the weight.
    weight = sequence.flip(torch.ones((), device=t_s.device, dtype=t_s.dtype))
    damp = weight * torch.exp(-torch.pi * sequence.linewidth_hz * t_s)
    own = [pools_decay([p for p in pools if chosen(p.name)], sequence, t_s) for chosen in groups]
    return torch.stack(own, 1) * damp[:, None]


def one_signal(signal: Any, weights: Any = None) -> Any:
    """``(sample,)`` of ``signal`` ``(coil, sample)``: combined by ``weights`` ``(coil,)``, or the first coil."""
    import torch

    if weights is None:
        return signal[0]
    with exact_products(signal):
        return torch.as_tensor(weights, device=signal.device).to(signal) @ signal


def real_amounts(known: Any, seen: Any) -> list[float]:
    """The real ``x`` that brings ``known x`` closest to ``seen``."""
    import torch

    known, seen = known.to(torch.complex128), seen.to(torch.complex128)
    with exact_products(known):
        a, b = (known.mH @ known).real, (known.mH @ seen[:, None]).real
    return torch.linalg.solve(a, b)[:, 0].tolist()
