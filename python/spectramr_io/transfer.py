"""Alias-preserving batch transfer: host pinning, host->device move, and a device prefetcher.

A collated batch often holds several keys over one buffer (fastMRI's ``kspace``/``input``/
``target``, NIfTI's four image keys). Per-key ``pin_memory()`` or ``.to(device)`` copies that
buffer once per key and breaks the aliasing. The functions here copy each **distinct storage
once** and rebuild every view (shape, stride, offset, dtype) over the copy, so the result has
the same alias structure as the input and moves the bytes of the input exactly once.

Stable API (the GPU batch stage builds on these; signatures change only with a version bump):

``to_device(batch, device, non_blocking=True, stream=None) -> batch``
    Every CPU tensor of ``batch`` (nested dict/list/tuple; other leaves unchanged) on
    ``device``. Each distinct storage is copied once as one byte span covering its views (a
    contiguous tensor alone in its storage moves with ``Tensor.to``), the spans into one device
    allocation per batch, on ``stream`` if given (allocation too), else on the current stream.
    A batch from the native pinned collate is one slab, so it moves as one ``cudaMemcpyAsync``;
    a ``device_items.HoledBatch`` (device item holes) is opened and filled there instead;
    each view costs one ``as_strided`` on the device. A caller that passes a
    side stream must make the consuming stream wait on it and call ``record_stream`` on the
    results before use; ``DevicePrefetcher`` does both. Tensors already on ``device`` pass
    through. Bytes are copied, never converted: the result is bitwise the input.
``pin_batch(batch) -> batch``
    Every pageable CPU storage copied once into one pinned slab from torch's caching host
    allocator, views rebuilt; storages already pinned pass through. The fallback for a Python
    ``collate_fn`` (the native collate pins in place, ``plane_item_pass(..., pin=True)``).
``DevicePrefetcher(batches, device, depth=2, stream=None)``
    Iterates ``batches`` and yields them on ``device``: the copies of the next ``depth``
    batches (``to_device`` on a side stream) are issued before batch k is yielded, so the H2D
    overlaps the consumer's work on batch k and absorbs loader jitter up to ``depth`` batches.
    ``depth`` is an int >= 1 (anything else raises) and is readable back as ``.depth``; each
    batch in flight holds its device copy, so device memory grows by ``depth`` batches. On hand-off the current stream waits on the copy's event and every device storage
    is ``record_stream``-ed on it, so the allocator never reuses it early.
``device_storages(batch) -> list[Tensor]``
    One tensor per distinct storage of ``batch`` (what to ``record_stream`` or to count bytes).

Views whose bytes cannot be carried this way (conjugate or negative bit, non-strided layouts)
are moved with ``Tensor.to`` on their own, which is correct and just not deduplicated.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import torch

__all__ = ["DevicePrefetcher", "device_storages", "pin_batch", "to_device"]

#: Span starts are rounded down to this (the native slab's alignment), so every itemsize divides
#: a rebuilt view's offset and a view keeps its alignment modulo 256 bytes on the copy.
_ALIGN = 256


def _leaves(obj: Any, out: list[torch.Tensor]) -> None:
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _leaves(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _leaves(v, out)


def _rebuild(obj: Any, new: dict[int, torch.Tensor]) -> Any:
    if isinstance(obj, torch.Tensor):
        return new.get(id(obj), obj)
    if isinstance(obj, dict):
        items = {k: _rebuild(v, new) for k, v in obj.items()}
        if type(obj) is dict:
            return items
        try:
            return type(obj)(items)
        except TypeError:
            return items
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(_rebuild(v, new) for v in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(_rebuild(v, new) for v in obj)
    return obj


def _carried(x: torch.Tensor) -> bool:
    """Whether ``x``'s bytes alone describe it (strided, no lazy conj/neg bit)."""
    return x.layout == torch.strided and not x.is_conj() and not x.is_neg() and x.numel() > 0


def _span(x: torch.Tensor) -> tuple[int, int]:
    """The bytes of ``x``'s storage its elements occupy, ``[lo, hi)``."""
    size = x.element_size()
    lo = x.storage_offset() * size
    last = sum((n - 1) * s for n, s in zip(x.shape, x.stride(), strict=True))
    return lo, lo + (last + 1) * size


def _remap(
    batch: Any,
    wanted: Callable[[torch.Tensor], bool],
    copy: Callable[[list[torch.Tensor]], list[torch.Tensor]],
    single: Callable[[torch.Tensor], torch.Tensor],
    lone: bool = False,
) -> Any:
    """``batch`` with each storage of a wanted tensor copied once by ``copy`` (the uint8 spans
    -> one uint8 copy of each, at an ``_ALIGN``-aligned offset) and its views rebuilt over the
    copy; ``single`` moves one uncarried tensor and, with ``lone``, a contiguous tensor that is
    alone in its storage (one op instead of a span copy and a rebuild)."""
    leaves: list[torch.Tensor] = []
    _leaves(batch, leaves)
    groups: dict[tuple[int, torch.device], list[torch.Tensor]] = {}
    new: dict[int, torch.Tensor] = {}
    for x in leaves:
        if id(x) in new or not wanted(x):
            continue
        if not _carried(x):
            new[id(x)] = single(x)
            continue
        groups.setdefault((x.untyped_storage().data_ptr(), x.device), []).append(x)
        new[id(x)] = x  # placeholder: claimed once, rebuilt below
    plans, srcs = [], []
    for members in groups.values():
        x = members[0]
        if lone and len(members) == 1 and x.is_contiguous():
            new[id(x)] = single(x)
            continue
        spans = [_span(m) for m in members]
        lo = min(sp[0] for sp in spans) // _ALIGN * _ALIGN
        hi = max(sp[1] for sp in spans)
        # Storages over one address may differ in length (two views of one numpy array).
        st = max((m.untyped_storage() for m in members), key=lambda u: u.nbytes())
        src = torch.empty(0, dtype=torch.uint8, device=x.device)
        srcs.append(src.set_(st, lo, (hi - lo,), (1,)))
        plans.append((members, spans, lo))
    typed: dict[tuple[int, torch.dtype], torch.Tensor] = {}
    for (members, spans, lo), dst in zip(plans, copy(srcs) if srcs else [], strict=True):
        base, storage = dst.storage_offset(), dst.untyped_storage()
        for x, (a, _) in zip(members, spans, strict=True):
            key = (storage.data_ptr(), x.dtype)
            if key not in typed:  # the copy's whole storage as one tensor of x's dtype
                t = torch.empty(0, dtype=x.dtype, device=dst.device)
                typed[key] = t.set_(storage)
            off = (base + a - lo) // x.element_size()
            new[id(x)] = typed[key].as_strided(x.shape, x.stride(), off)
    return _rebuild(batch, new)


def _packed(srcs: list[torch.Tensor], **empty_kw: Any) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """One uint8 buffer holding every span of ``srcs`` at ``_ALIGN``-aligned offsets, and the
    span-sized region of it each one is copied into."""
    offs, total = [], 0
    for s in srcs:
        offs.append(total)
        total += -(-s.numel() // _ALIGN) * _ALIGN
    buf = torch.empty(total, dtype=torch.uint8, **empty_kw)
    return buf, [buf[o : o + s.numel()] for o, s in zip(offs, srcs, strict=True)]


def to_device(
    batch: Any,
    device: torch.device | str | int,
    non_blocking: bool = True,
    stream: torch.cuda.Stream | None = None,
) -> Any:
    """``batch`` on ``device``, each distinct storage copied once (see the module doc)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    from spectramr_io import device_items

    if isinstance(batch, device_items.HoledBatch):
        if device.type != "cuda":
            raise ValueError(f"a batch with device item holes moves to CUDA only, not {device}")
        return device_items.to_device(batch, device, non_blocking, stream)

    def wanted(x: torch.Tensor) -> bool:
        return x.device != device

    def copy(srcs: list[torch.Tensor]) -> list[torch.Tensor]:
        _, dsts = _packed(srcs, device=device)  # one device allocation per batch
        return [d.copy_(s, non_blocking=non_blocking) for d, s in zip(dsts, srcs, strict=True)]

    def single(x: torch.Tensor) -> torch.Tensor:
        return x.to(device, non_blocking=non_blocking)

    if stream is None:
        return _remap(batch, wanted, copy, single, lone=True)
    with torch.cuda.stream(stream):
        return _remap(batch, wanted, copy, single, lone=True)


def pin_batch(batch: Any) -> Any:
    """``batch`` with each pageable CPU storage pinned once (see the module doc)."""

    def wanted(x: torch.Tensor) -> bool:
        return x.device.type == "cpu" and not x.is_pinned()

    def copy(srcs: list[torch.Tensor]) -> list[torch.Tensor]:
        _, dsts = _packed(srcs, pin_memory=True)  # one pinned slab per batch
        return [d.copy_(s) for d, s in zip(dsts, srcs, strict=True)]

    return _remap(batch, wanted, copy, lambda x: x.pin_memory())


def device_storages(batch: Any) -> list[torch.Tensor]:
    """One tensor per distinct storage of ``batch``, in first-seen order."""
    leaves: list[torch.Tensor] = []
    _leaves(batch, leaves)
    seen: dict[tuple[int, str], torch.Tensor] = {}
    for x in leaves:
        if x.layout == torch.strided and x.numel():
            seen.setdefault((x.untyped_storage().data_ptr(), str(x.device)), x)
    return list(seen.values())


class DevicePrefetcher:
    """Yield ``batches`` on ``device`` with the next ``depth`` copies in flight (module doc)."""

    def __init__(
        self,
        batches: Iterable[Any],
        device: torch.device | str | int,
        depth: int = 2,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError(f"depth={depth!r}: an int >= 1 (batches in flight) is required")
        self.batches, self.depth = batches, depth
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"DevicePrefetcher overlaps CUDA copies; {self.device} is not CUDA")
        self.stream = stream

    def __len__(self) -> int:
        return len(self.batches)  # type: ignore[arg-type]

    def __iter__(self) -> Iterator[Any]:
        from spectramr_io.device_items import consumer

        side = self.stream or torch.cuda.Stream(self.device)
        with consumer():  # a loader pass created here may serve device item holes
            source = iter(self.batches)
        queue: deque[tuple[Any, torch.cuda.Event]] = deque()

        def issue() -> bool:
            try:
                with consumer():
                    host = next(source)
            except StopIteration:
                return False
            moved = to_device(host, self.device, True, side)
            event = torch.cuda.Event()
            event.record(side)
            queue.append((moved, event))
            return True

        for _ in range(self.depth):
            if not issue():
                break
        while queue:
            moved, event = queue.popleft()
            current = torch.cuda.current_stream(self.device)
            current.wait_event(event)
            for t in device_storages(moved):
                if t.device.type == "cuda":
                    t.record_stream(current)
            issue()
            yield moved
