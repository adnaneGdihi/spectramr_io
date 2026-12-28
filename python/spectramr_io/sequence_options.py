"""Checks of the options that the sequence writers share: times on the raster, whole numbers, angles, names."""

from __future__ import annotations

import math
from collections.abc import Collection

__all__ = [
    "RASTER", "choice", "dummy_count", "echo_time", "flip_angle", "raster", "switch", "up", "whole",
]  # fmt: skip

#: Of blocks and gradients, in us.
RASTER = 10


def raster(name: str, ms: float) -> int:
    """``ms`` in whole us on the 10 us raster, or an error naming it."""
    us = round(ms * 1e3)
    if not ms > 0 or abs(us - ms * 1e3) > 1e-6 or us % RASTER:
        raise ValueError(f"{name} must be a positive multiple of 0.01 ms, got {ms}")
    return us


def up(us: float) -> int:
    return math.ceil(us / RASTER - 1e-9) * RASTER


def echo_time(te_ms: float, *, refocused: bool) -> int:
    """``te_ms`` in us; that of a spin echo has its half on the raster too."""
    te = raster("te_ms", te_ms)
    if refocused and te % (2 * RASTER):
        raise ValueError(f"te_ms must be a multiple of 0.02 ms, got {te_ms}")
    return te


def whole(name: str, v: object, least: int = 1) -> int:
    """``v``, refused unless it is a whole number from ``least``."""
    if isinstance(v, bool) or not isinstance(v, int) or v < least:
        raise ValueError(f"{name} must be a whole number from {least}, got {v!r}")
    return v


def switch(name: str, v: object) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"{name} must be a bool, got {v!r}")
    return v


def choice(name: str, value: str, known: Collection[str]) -> None:
    """Refuses a ``value`` that is not among ``known``."""
    if value not in known:
        raise ValueError(f"unknown {name} {value!r}; known: {sorted(known)}")


def dummy_count(given: int | None, tr_ms: float) -> int:
    """``given`` dummy repetitions, or as many as last 3 s."""
    return math.ceil(3000.0 / tr_ms) if given is None else whole("dummies", given, 0)


def flip_angle(name: str, deg: float, most: float = 180.0) -> float:
    if not 0 < deg <= most:
        raise ValueError(f"{name} must be in (0, {most:g}] degrees, got {deg}")
    return float(deg)
