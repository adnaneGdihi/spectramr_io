"""A bounded store of what depends on one object that does not change, and a geometry: the scans of one
protocol prepare a parsed sequence once, and the steps that paint a net of vessels its lumen."""

from __future__ import annotations

import threading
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


class _Once:
    """What ``make`` returns, made by the first thread that asks. The others wait for it here, not
    for the whole store. A failure is not kept."""

    def __init__(self, make: Callable[[], Any]) -> None:
        self._make: Callable[[], Any] | None = make
        # Reentrant, so a ``make`` that asks for itself recurses until it raises and does not hang.
        self._lock, self._value = threading.RLock(), None

    def value(self) -> Any:
        with self._lock:
            if self._make is not None:
                self._value = self._make()
                self._make = None  # and what it holds
            return self._value


class Kept:
    """The last ``size`` results of :meth:`of`, least recently used first out. Threads may share it:
    what two ask for at once is made once, and different keys are made side by side. A ``make`` may
    ask the store for other keys, as long as those never lead back to its own."""

    def __init__(self, size: int) -> None:
        self._size, self._lock = size, threading.RLock()
        self._rows: OrderedDict[Hashable, tuple[Any, _Once]] = OrderedDict()

    def of(self, native: Any, key: Hashable, make: Callable[[], Any]) -> Any:
        """``make()`` of the object ``native``, such as a parsed sequence, under ``key``. The entry holds
        ``native``, so that its id names no other. A ``make`` that raises leaves no entry."""
        at = (id(native), key)
        with self._lock:
            row = self._rows.get(at)
            if row is None:
                row = self._rows[at] = native, _Once(make)
                while len(self._rows) > self._size:
                    self._rows.popitem(last=False)
            else:
                self._rows.move_to_end(at)
        try:
            return row[1].value()
        except BaseException:
            with self._lock:
                if self._rows.get(at) is row:
                    del self._rows[at]
            raise
