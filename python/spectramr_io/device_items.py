"""The device item tier: items the consumer holds in accelerator memory, so a batch carries a
hole in their place and the host never clones, collates or copies their bytes again.

Off by default. ``reader_cache_configure_device_items(budget_bytes)`` turns it on for the
process (the budget is stamped by ``reader_cache_provenance()`` as ``device_item_budget_bytes``);
which items are held is decided by the reader cache in Rust, under the item tier's policy and the
loader's schedule, and the bytes live here, allocated through torch's caching allocator on the
stream that was current when the batch was moved (the training stream).

Holes are produced only by a loader pass created inside ``DevicePrefetcher`` (its consumer
scope); a plain ``for batch in loader`` never sees one. Such a pass hands out each batch with a
device entry as a ``HoledBatch``: not a dict, and every access to it raises (indexing,
iteration, attributes such as ``.to``, ``len``, pickling, ``torch.save``, copying), so the zeros
of a hole can never be read as data. Only ``spectramr_io.to_device`` opens it: it copies
everything but the holes to the device, fills each hole from the device copy, admits each listed
miss, and returns a batch bitwise equal to the batch without the tier, with the same keys,
shapes, dtypes and storage layout.
"""

from __future__ import annotations

from typing import Any

import torch

from spectramr_io import _native
from spectramr_io.transfer import _carried, _leaves, _packed, _remap, _span

_REFUSED = (
    "a HoledBatch holds device item holes (zero data in place of items held on the device) and "
    "opens only through spectramr_io.to_device / DevicePrefetcher"
)


class HoledBatch:
    """A host batch with device item holes; only ``spectramr_io.to_device`` opens it, once."""

    __slots__ = ("_batch", "_rows")

    def __init__(self, batch: dict, rows: list) -> None:
        object.__setattr__(self, "_batch", batch)
        object.__setattr__(self, "_rows", rows)

    def __getattribute__(self, name: str) -> Any:
        if name == "__class__":
            return object.__getattribute__(self, name)
        raise RuntimeError(f"{_REFUSED}; .{name} was read")

    def __setattr__(self, name: str, value: Any) -> None:
        raise RuntimeError(_REFUSED)

    def _refuse(self, *args: Any, **kw: Any) -> Any:
        raise RuntimeError(_REFUSED)

    __getitem__ = __setitem__ = __delitem__ = __iter__ = __len__ = __contains__ = _refuse
    __bool__ = __reduce__ = __reduce_ex__ = __getstate__ = __copy__ = __deepcopy__ = _refuse
    __eq__ = __ne__ = __array__ = __torch_function__ = _refuse

    def __repr__(self) -> str:
        return f"<HoledBatch: {_REFUSED}>"

    __hash__ = object.__hash__


def _open(holed: HoledBatch) -> tuple[dict, list]:
    """The batch and manifest of ``holed``, which can be opened once."""
    batch = object.__getattribute__(holed, "_batch")
    if batch is None:
        raise RuntimeError("this HoledBatch was already moved to the device")
    rows = object.__getattribute__(holed, "_rows")
    object.__setattr__(holed, "_batch", None)
    return batch, rows


class consumer:
    """The device consumer scope: a loader pass created inside it may produce holes."""

    def __enter__(self) -> None:
        self.prev = _native._device_items_consumer(True)

    def __exit__(self, *exc: object) -> None:
        _native._device_items_consumer(self.prev)

#: (index id, item) -> the device copy of each distinct slot region, in leaf order.
_HELD: dict[tuple[int, int], list[torch.Tensor]] = {}

#: Bytes moved host->device and filled device->device for batches with a manifest.
COUNTERS = {"h2d_bytes": 0, "fill_bytes": 0, "batches": 0}


def held_bytes() -> int:
    """Device bytes this process holds for the tier."""
    return sum(t.numel() * t.element_size() for ts in _HELD.values() for t in ts)


def _slot_views(leaves: list[torch.Tensor], slot: int) -> list[torch.Tensor]:
    """Each distinct region slot ``slot`` occupies across ``leaves`` (aliased views once)."""
    seen: dict[tuple[int, int, int, torch.dtype], torch.Tensor] = {}
    for x in leaves:
        if x.dim() == 0:
            raise RuntimeError(
                "spectramr_io device item tier: a batch with holes holds a 0-d tensor; every "
                "leaf of a default-collated batch is stacked along the batch dimension"
            )
        v = x[slot]
        lo, hi = _span(v) if v.numel() else (0, 0)
        seen.setdefault((v.untyped_storage().data_ptr() + lo, hi - lo, v.dim(), v.dtype), v)
    return list(seen.values())


def _hole_ranges(leaves: list[torch.Tensor], slots: list[int]) -> list[tuple[int, int]]:
    """The host byte ranges ``[a, b)`` the hole slots occupy, merged and sorted."""
    out = []
    for s in slots:
        for v in _slot_views(leaves, s):
            if _carried(v):
                lo, hi = _span(v)
                base = v.untyped_storage().data_ptr()
                out.append((base + lo, base + hi))
    out.sort()
    merged: list[tuple[int, int]] = []
    for a, b in out:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _copy_around(dst: torch.Tensor, src: torch.Tensor, holes, non_blocking: bool) -> None:
    """Copy uint8 ``src`` into ``dst`` except the bytes inside ``holes`` (absolute ranges)."""
    p, n, at = src.data_ptr(), src.numel(), 0
    for a, b in holes:
        a, b = max(a - p, 0), min(b - p, n)
        if b <= a:
            continue
        if a > at:
            dst[at:a].copy_(src[at:a], non_blocking=non_blocking)
            COUNTERS["h2d_bytes"] += a - at
        at = b
    if at < n:
        dst[at:].copy_(src[at:], non_blocking=non_blocking)
        COUNTERS["h2d_bytes"] += n - at


def to_device(holed: HoledBatch, device: torch.device, non_blocking: bool, stream) -> Any:
    """``transfer.to_device`` for a ``HoledBatch`` (module doc)."""
    host, rows = _open(holed)
    leaves: list[torch.Tensor] = []
    _leaves(host, leaves)
    holes = _hole_ranges(leaves, [r[0] for r in rows if r[3]])
    side = stream or torch.cuda.current_stream(device)
    training = torch.cuda.current_stream(device)

    def copy(srcs: list[torch.Tensor]) -> list[torch.Tensor]:
        _, dsts = _packed(srcs, device=device)
        for d, s in zip(dsts, srcs, strict=True):
            _copy_around(d, s, holes, non_blocking)
        return dsts

    def single(x: torch.Tensor) -> torch.Tensor:
        if not _carried(x) or not x.is_contiguous():
            return x.to(device, non_blocking=non_blocking)
        out = torch.empty_like(x, device=device)
        src = x.reshape(-1).view(torch.uint8)
        _copy_around(out.reshape(-1).view(torch.uint8), src, holes, non_blocking)
        return out

    with torch.cuda.stream(side):
        moved = _remap(host, lambda x: x.device != device, copy, single, lone=True)
        out: list[torch.Tensor] = []
        _leaves(moved, out)
        for slot, index_id, item, hole in rows:
            views = _slot_views(out, slot)
            key = (index_id, item)
            if hole:
                kept = _HELD.get(key)
                if kept is None or len(kept) != len(views):
                    raise RuntimeError(
                        f"spectramr_io device item tier: item {item} of index {index_id:x} "
                        "arrived as a hole but its device copy is missing"
                    )
                for v, k in zip(views, kept, strict=True):
                    v.copy_(k, non_blocking=True)
                    k.record_stream(side)
                    COUNTERS["fill_bytes"] += k.numel() * k.element_size()
                _native._device_items_release(index_id, item)
            elif key not in _HELD:
                nbytes = sum(v.numel() * v.element_size() for v in views)
                if _native._device_items_admit(index_id, item, nbytes):
                    with torch.cuda.stream(training):
                        kept = [torch.empty_like(v, memory_format=torch.contiguous_format)
                                for v in views]
                    for k, v in zip(kept, views, strict=True):
                        k.copy_(v, non_blocking=True)
                        k.record_stream(side)
                    _HELD[key] = kept
    COUNTERS["batches"] += 1
    for key in _native._device_items_drain():
        _HELD.pop(tuple(key), None)
    return moved
