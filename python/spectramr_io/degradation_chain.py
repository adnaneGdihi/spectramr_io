"""An ordered, compounded degradation chain with a fixed severity per axis, on the host.

``DegradationChain(links, requirements=())`` is ``degradation_chain.DegradationChain``: the fitted
object ``[(axis, theta), ...]``. Everything the owner refuses is refused here at construction:
an empty chain, an unknown or native-only axis (:class:`UnapplicableAxisError`), a dual-bank axis
(:class:`UnreplayableAxisError`), a theta outside [0, 1] (``ValueError``), a registry axis with no
2-D slice implementation (``ValueError``) and an axis whose declared requirement is not listed in
``requirements`` (:class:`MissingInput`). ``requirements`` names the inputs the caller will have:
``multicoil``, ``qmaps``, ``fat_map``, ``vessel_map``, ``trajectory_radial``, ``sequence_epi``.

``apply(x, seed=...)`` takes the canonical ``(B, C, H, W)`` complex64 or float32 array, lifts a
real input to complex once, runs every link complex in and out and returns the float32 magnitude.
Each link is seeded ``derive_axis_seed(seed, axis)``, so a compound is bitwise the same
``degrade_into`` calls made one link at a time. Noise draws match torch in distribution only.
``inputs`` maps a kernel input (``vessel_map``, ``qmaps`` as a dict, ...) to its array; a link
reads the ones it declares, and ``voxel_mm`` is the owners' unknown voxel unless given.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io import _native

__all__ = [
    "ChainLink",
    "DegradationChain",
    "MissingInput",
    "UnapplicableAxisError",
    "UnreplayableAxisError",
]

UnapplicableAxisError = _native.UnapplicableAxisError
UnreplayableAxisError = _native.UnreplayableAxisError
MissingInput = _native.MissingInput


@dataclass(frozen=True, slots=True)
class ChainLink:
    """One degradation at one severity."""

    axis: str
    theta: float


class DegradationChain:
    """An ordered compound of registry degradations at fixed severities."""

    __slots__ = ("_core", "_requirements", "links")

    def __init__(self, links: Iterable[ChainLink], requirements: Iterable[str] = ()) -> None:
        self.links = tuple(links)
        self._requirements = tuple(requirements)
        self._core = _native.DegradationChainCore(
            [(link.axis, float(link.theta)) for link in self.links], list(self._requirements)
        )

    @property
    def axes(self) -> tuple[str, ...]:
        return tuple(self._core.axes)

    @property
    def thetas(self) -> tuple[float, ...]:
        return tuple(self._core.thetas)

    def with_thetas(self, thetas: Sequence[float]) -> DegradationChain:
        """Same axes, new severities: the fitter's per-iteration constructor."""
        core = self._core.with_thetas([float(t) for t in thetas])
        return DegradationChain(
            [ChainLink(a, t) for a, t in zip(core.axes, core.thetas, strict=True)],
            self._requirements,
        )

    def apply(
        self,
        x: np.ndarray,
        *,
        seed: int,
        inputs: Mapping[str, Any] | None = None,
        threads: int | None = None,
    ) -> np.ndarray:
        """Compound every link onto ``x`` in order; the float32 magnitude, ``x``'s shape."""
        x = np.ascontiguousarray(x)
        out = np.empty(x.shape, dtype=np.float32)
        self._core.apply_into(x, out, int(seed), dict(inputs) if inputs else None, threads)
        return out

    def to_digital_twin_config(self) -> dict[str, Any]:
        """The ``DigitalTwinConfig`` fields this chain replays as; every native stage pinned to 0."""
        return self._core.to_digital_twin_config()

    def __repr__(self) -> str:
        return f"DegradationChain(links={self.links!r})"
