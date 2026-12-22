"""Host helpers of the NEX file layer: the thread count, ordered fan-out and device placement."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.dispatch import resolved

__all__ = ["file_threads", "host", "is_host", "map_ordered", "on_device"]


def is_host(device: Any) -> bool:
    """Whether ``device`` (a ``torch.device`` or its string) is the CPU."""
    return str(getattr(device, "type", device)).split(":")[0] == "cpu"


def on_device(device: Any, arrays: list[np.ndarray]) -> list[Any]:
    if is_host(device):
        return arrays
    import torch

    return [torch.from_numpy(a).to(device) for a in arrays]


def host(a: Any) -> np.ndarray:
    return a if isinstance(a, np.ndarray) else resolved(a.cpu()).numpy()


def file_threads(threads: int | None) -> int:
    """``threads`` of the file layer, resolved and validated by the native owner (``None``: the library's)."""
    return _native.resolve_threads(threads)


def map_ordered(fn: Any, items: Sequence[Any], workers: int) -> list[Any]:
    """``fn`` over ``items`` in order on up to ``workers`` threads (the native calls release the GIL)."""
    if workers <= 1 or len(items) <= 1:
        return [fn(i) for i in items]
    with ThreadPoolExecutor(min(workers, len(items))) as pool:
        return list(pool.map(fn, items))
