"""Several receive fields of one object in one play: what lays a phase or an amplitude on each cell as it is received. SIMULATED.

The signal is linear in the receive field, so scans that differ only in a complex factor per cell, such as the offsets of a shear
wave, need the magnetisation once. :func:`play_factors` plays all of them as one array of coils.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

__all__ = ["play_factors"]


def play_factors(
    seq: Any, maps: Any, scanner: Any, factors: Any, *, matrix: tuple[int, int], noise_seed: int | None, **options: Any,
) -> tuple[Any, Any]:  # fmt: skip
    """``(signal (factor, coil, sample), Played)`` of ``play`` with the signal of every cell times ``factors`` ``(factor, h, w)``. Each has
    noise of its own."""
    import numpy as np
    import torch

    from spectramr_io.scanner_twin import object_coils, play

    if factors.shape[1:] != maps.pd.shape or factors.device != maps.pd.device:
        raise ValueError("play_factors: the factors are not on the grid of the maps")
    n = len(factors)
    coils = object_coils(replace(scanner, coil_coupling=None), maps, matrix)
    each = lambda m: None if m is None else np.kron(np.eye(n), np.asarray(m))  # noqa: E731
    every = replace(
        scanner, n_coils=n * scanner.n_coils, coil_seed=None,
        coil_maps=(factors.to(torch.complex64)[:, None] * coils[None]).flatten(0, 1),
        noise_covariance=each(scanner.noise_covariance), coil_coupling=each(scanner.coil_coupling),
    )  # fmt: skip
    played = play(seq, maps, every, matrix=matrix, noise_seed=noise_seed, **options)
    return played.signal.unflatten(0, (n, scanner.n_coils)), played
