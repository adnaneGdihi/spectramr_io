"""MRI data I/O and loading for spectramr; the compiled core is :mod:`spectramr_io._native`.

Every attribute of the core is reachable here, including underscore names that ``import *``
skips, so ``spectramr_io.<name>`` is the one spelling callers use.
"""

from __future__ import annotations

from typing import Any

from spectramr_io import _native
from spectramr_io._native import *  # noqa: F403

__all__ = [name for name in dir(_native) if not name.startswith("__")]


def __getattr__(name: str) -> Any:
    try:
        return getattr(_native, name)
    except AttributeError:
        raise AttributeError(f"module 'spectramr_io' has no attribute {name!r}") from None


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
