"""MRI data I/O and loading for spectramr; the compiled core is :mod:`spectramr_io._native`.

Every attribute of the core is reachable here, including underscore names that ``import *``
skips, so ``spectramr_io.<name>`` is the one spelling callers use. The alias-preserving batch
transfer (``to_device``, ``pin_batch``, ``DevicePrefetcher``, ``device_storages``) lives in
:mod:`spectramr_io.transfer` and is loaded on first use, since it needs torch.
"""

from __future__ import annotations

from typing import Any

from spectramr_io import _native
from spectramr_io._native import *  # noqa: F403

_TRANSFER = ("DevicePrefetcher", "device_storages", "pin_batch", "to_device")
__all__ = [name for name in dir(_native) if not name.startswith("__")] + list(_TRANSFER)


def __getattr__(name: str) -> Any:
    if name in _TRANSFER:
        from spectramr_io import transfer

        return getattr(transfer, name)
    try:
        return getattr(_native, name)
    except AttributeError:
        raise AttributeError(f"module 'spectramr_io' has no attribute {name!r}") from None


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
