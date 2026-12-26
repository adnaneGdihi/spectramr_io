"""A bounded store of what depends on a parsed sequence and its geometry only, so that the scans of
one protocol prepare it once."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any

import numpy as np

__all__ = ["Kept", "frozen"]


def frozen(value: Any) -> Hashable:
    """``value`` as part of a key: arrays by their bytes, sequences by their items."""
    if isinstance(value, np.ndarray):
        return value.shape, value.dtype.str, value.tobytes()
    if isinstance(value, (list, tuple)):
        return tuple(frozen(v) for v in value)
    return value


class Kept:
    """The last ``size`` results of :meth:`of`, least recently used first out."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._rows: OrderedDict[Hashable, tuple[Any, Any]] = OrderedDict()

    def of(self, native: Any, key: Hashable, make: Callable[[], Any]) -> Any:
        """``make()`` of the native sequence ``native`` under ``key``. The entry holds ``native``, so
        that its id names no other sequence."""
        at = (id(native), key)
        row = self._rows.get(at)
        if row is None:
            row = self._rows[at] = native, make()
            while len(self._rows) > self._size:
                self._rows.popitem(last=False)
        else:
            self._rows.move_to_end(at)
        return row[1]
