"""A functional series with several echoes per excitation. SIMULATED data.

The trains of the echoes follow each other after one excitation, and a gradient echo leaves nothing behind that a later one would
see. So the signal of each train is that of a series with this echo time alone: the echoes are made one by one, with the same
brain, head motion and physiology, and thermal noise of their own.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

from spectramr_io import _native
from spectramr_io.functional_series import FunctionalProtocol, FunctionalSeries, functional_series

__all__ = ["MultiEchoSeries", "multi_echo_series"]


@dataclass(frozen=True)
class MultiEchoSeries:
    """``echoes``: the series at each of ``te_ms``, with the truth at that echo time."""

    echoes: tuple[FunctionalSeries, ...]
    te_ms: tuple[float, ...]
    simulated: bool = True

    @property
    def kspace(self) -> Any:
        """``(echo, volume, slice, coil, ny, nx)``."""
        import torch

        return torch.stack([e.kspace for e in self.echoes])

    def magnitude(self) -> Any:
        """``(echo, volume, slice, ny, nx)``."""
        import torch

        return torch.stack([e.magnitude() for e in self.echoes])


def multi_echo_series(
    maps: Any, scanner: Any, protocol: FunctionalProtocol, spec: Any, te_ms: Sequence[float], *,
    noise_seed: int | None, **options: Any,
) -> MultiEchoSeries:  # fmt: skip
    """``functional_series`` at each of ``te_ms``, rising, which replace ``protocol.te_ms``; ``options`` are its own. A readout that
    begins before the last has ended is refused. It costs one series per echo."""
    times = tuple(float(t) for t in te_ms)
    if len(times) < 2 or any(b <= a for a, b in pairwise(times)):
        raise ValueError(f"multi_echo_series: te_ms are two or more rising echo times, got {times}")
    if protocol.refocused:
        raise ValueError(
            f"multi_echo_series: {protocol.family} has one refocusing pulse and one echo; use echo_planar"
        )
    one = maps[0] if isinstance(maps, (list, tuple)) else maps
    protocols = [replace(protocol, te_ms=t) for t in times]
    spans = []
    for p in protocols:
        events = p.sequence(float(one.slice_mm)).timeline()
        since = [e.sample_times_s - e.t_excitation_s for e in events]
        spans.append((min(s.min() for s in since) * 1e3, max(s.max() for s in since) * 1e3))
    for (_, end), (begin, _), te in zip(spans, spans[1:], times[1:], strict=False):
        if begin <= end:
            raise ValueError(
                f"multi_echo_series: the readout of te_ms {te:g} begins at {begin:.1f} ms, before the one ahead of "
                f"it ends at {end:.1f} ms; space the echoes further, or read a smaller matrix or a shorter dwell_us"
            )
    out = []
    for i, p in enumerate(protocols):
        seed = (
            None if noise_seed is None else _native.derive_seed(noise_seed, "functional_echo", [i])
        )
        out.append(functional_series(maps, scanner, p, spec, noise_seed=seed, **options))
    return MultiEchoSeries(tuple(out), times)
