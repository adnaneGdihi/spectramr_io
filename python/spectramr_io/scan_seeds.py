"""The noise seeds of a scan that is made of several."""

from __future__ import annotations

from spectramr_io import _native

__all__ = ["scan_seed"]


def scan_seed(noise_seed: int | None, name: str, *index: int) -> int | None:
    """The seed of part ``index`` of the scan ``name``, ``None`` for one without noise. Derived, so that scans of consecutive seeds share no
    noise."""
    return None if noise_seed is None else _native.derive_seed(int(noise_seed), name, list(index))
