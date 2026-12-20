"""Alias-preserving batch transfer: host pinning and the host->device move.

A collated batch often holds several keys over one buffer (fastMRI's ``kspace``/``input``/
``target``, NIfTI's four image keys). Per-key ``pin_memory()`` or ``.to(device)`` copies that
buffer once per key and breaks the aliasing. The functions here copy each **distinct storage
once** and rebuild every view (shape, stride, offset, dtype) over the copy, so the result has
the same alias structure as the input and moves the bytes of the input exactly once.

Autograd counters: views whose byte spans intersect (transitively, any dtype) are built from one
uint8 tensor and share its version counter, so an in-place write through one is seen by autograd
through the others; disjoint views of one storage get separate counters and do not trip each other.

Stable API (the GPU batch stage builds on these; signatures change only with a version bump):

``to_device(batch, device, non_blocking=True, stream=None, host_keys=frozenset()) -> batch``
    Every CPU tensor of ``batch`` (nested dict/list/tuple/namedtuple; a scalar, ``str``,
    ``bytes``, ``None`` or numpy leaf is unchanged, any other leaf raises ``TypeError``) on
    ``device``; the top-level dict keys in ``host_keys`` are left on the host untouched. Each
    distinct storage is copied once as one byte span covering its views (a
    contiguous tensor alone in its storage moves with ``Tensor.to``), the spans into one device
    allocation per batch, on ``stream`` if given (allocation too), else on the current stream.
    A batch from the native pinned collate is one slab, so it moves as one ``cudaMemcpyAsync``;
    a ``device_items.HoledBatch`` (device item holes) is opened and filled there instead;
    each view costs one ``as_strided`` on the device. A caller that passes a
    side stream must make the consuming stream wait on it and call ``record_stream`` on the
    results before use; ``spectramr_io.prefetch.DevicePrefetcher`` does both. Tensors already on ``device`` pass
    through. Bytes are copied, never converted: the result is bitwise the input.
``pin_batch(batch) -> batch``
    Every pageable CPU storage copied once into one pinned slab from torch's caching host
    allocator, views rebuilt; storages already pinned pass through. The fallback for a Python
    ``collate_fn`` (the native collate pins in place, ``plane_item_pass(..., pin=True)``).
``device_storages(batch, host_keys=frozenset()) -> list[Tensor]``
    One tensor per distinct storage of ``batch`` outside the top-level ``host_keys`` (what to
    ``record_stream`` or to count bytes).

Views whose bytes cannot be carried this way (conjugate or negative bit, non-strided layouts)
are moved with ``Tensor.to`` on their own, which is correct and just not deduplicated.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

__all__ = ["device_storages", "pin_batch", "to_device"]

#: Span starts are rounded down to this (the native slab's alignment), so every itemsize divides
#: a rebuilt view's offset and a view keeps its alignment modulo 256 bytes on the copy.
_ALIGN = 256
#: A component's byte view starts on this boundary, so every itemsize (<= 16) divides its offset.
_UNIT = 16

_PLAIN = (int, float, complex, str, bytes, type(None), np.ndarray, np.generic)


def _leaves(obj: Any, out: list[torch.Tensor]) -> None:
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _leaves(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _leaves(v, out)
    elif not isinstance(obj, _PLAIN):
        raise TypeError(
            f"unsupported batch leaf {type(obj).__name__}: batches hold tensors in "
            "dict/list/tuple containers"
        )


def _like(obj: dict, items: dict) -> dict:
    """``items`` in the mapping type of ``obj`` (a plain dict when that type refuses a mapping)."""
    if type(obj) is dict:
        return items
    try:
        return type(obj)(items)
    except TypeError:
        return items


def _rebuild(obj: Any, new: dict[int, torch.Tensor]) -> Any:
    if isinstance(obj, torch.Tensor):
        return new.get(id(obj), obj)
    if isinstance(obj, dict):
        return _like(obj, {k: _rebuild(v, new) for k, v in obj.items()})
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
    if x.is_contiguous():
        return lo, lo + x.numel() * size
    last = sum((n - 1) * s for n, s in zip(x.shape, x.stride(), strict=True))
    return lo, lo + (last + 1) * size


def _components(
    members: list[torch.Tensor], spans: list[tuple[int, int]]
) -> list[tuple[list[tuple[torch.Tensor, int]], int, int]]:
    """Members whose spans intersect, transitively, as ``([(member, span start)], lo, hi)``;
    span overlap over-approximates byte overlap, so it can only merge counters, never split."""
    order = sorted(range(len(members)), key=lambda i: spans[i])
    comps: list[tuple[list[tuple[torch.Tensor, int]], int, int]] = []
    for i in order:
        a, b = spans[i]
        if comps and a < comps[-1][2]:
            items, lo, hi = comps[-1]
            items.append((members[i], a))
            comps[-1] = (items, lo, max(hi, b))
        else:
            comps.append(([(members[i], a)], a, b))
    return comps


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
        if hi > st.nbytes():  # set_ past the end would silently resize the storage
            raise ValueError(f"span [{lo}, {hi}) exceeds the {st.nbytes()}-byte storage")
        src = torch.empty(0, dtype=torch.uint8, device=x.device)
        srcs.append(src.set_(st, lo, (hi - lo,), (1,)))
        plans.append((_components(members, spans), lo))
    for (comps, lo), dst in zip(plans, copy(srcs) if srcs else [], strict=True):
        base, storage = dst.storage_offset(), dst.untyped_storage()
        for items, clo, chi in comps:
            c0 = clo // _UNIT * _UNIT
            start, n = base + c0 - lo, chi - c0
            # copy is a callback: a destination off the grid or short of its span must not set_.
            if start % _UNIT or start < base or start + n > base + dst.numel():
                raise ValueError(f"copy span [{start}, {start + n}) is outside its region")
            if len(items) == 1:  # a lone member: one typed set_, its own counter
                x, a = items[0]
                t = torch.empty(0, dtype=x.dtype, device=dst.device)
                off = (start + a - c0) // x.element_size()
                new[id(x)] = t.set_(storage, off, x.shape, x.stride())
                continue
            u = torch.empty(0, dtype=torch.uint8, device=dst.device)
            u = u.set_(storage, start, (n,), (1,))
            typed: dict[torch.dtype, torch.Tensor] = {}
            for x, a in items:
                if x.dtype not in typed:  # views of u share u's version counter
                    k = n // x.element_size() * x.element_size()
                    typed[x.dtype] = u[:k].view(x.dtype)
                m = typed[x.dtype]
                off = m.storage_offset() + (a - c0) // x.element_size()
                new[id(x)] = m.as_strided(x.shape, x.stride(), off)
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


def _host_keys(host_keys: Any) -> frozenset[str]:
    if not isinstance(host_keys, (set, frozenset)) or not all(isinstance(k, str) for k in host_keys):
        raise ValueError(f"host_keys={host_keys!r}: a set of str (top-level keys) is required")
    return frozenset(host_keys)


def _split(batch: Any, host_keys: frozenset[str]) -> dict[Any, Any]:
    """The top-level entries of ``batch`` not in ``host_keys``."""
    if not isinstance(batch, dict):
        raise TypeError(f"host_keys needs a dict batch, got {type(batch).__name__}")
    missing = sorted(host_keys - batch.keys(), key=str)
    if missing:
        raise KeyError(f"host_keys {missing} are not keys of the batch {sorted(batch, key=str)}")
    return {k: v for k, v in batch.items() if k not in host_keys}


def to_device(
    batch: Any,
    device: torch.device | str | int,
    non_blocking: bool = True,
    stream: torch.cuda.Stream | None = None,
    host_keys: set[str] | frozenset[str] = frozenset(),
) -> Any:
    """``batch`` on ``device``, each distinct storage copied once (see the module doc)."""
    from spectramr_io import device_items, dispatch

    device = dispatch.normalise(torch.device(device))
    keys = _host_keys(host_keys)

    if isinstance(batch, device_items.HoledBatch):
        if keys:  # a hole zeroes its item in every key, so a host key would read zeros
            raise ValueError("host_keys cannot be combined with a batch with device item holes")
        if device.type != "cuda":
            raise ValueError(f"a batch with device item holes moves to CUDA only, not {device}")
        return device_items.to_device(batch, device, non_blocking, stream)
    if keys:
        moved = to_device(_split(batch, keys), device, non_blocking, stream)
        return _like(batch, {k: batch[k] if k in keys else moved[k] for k in batch})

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


def device_storages(batch: Any, host_keys: frozenset[str] = frozenset()) -> list[torch.Tensor]:
    """One tensor per distinct storage of ``batch`` outside ``host_keys``, in first-seen order."""
    leaves: list[torch.Tensor] = []
    _leaves({k: v for k, v in batch.items() if k not in host_keys} if host_keys else batch, leaves)
    seen: dict[tuple[int, torch.device], torch.Tensor] = {}
    for x in leaves:
        if x.layout == torch.strided and x.numel():
            seen.setdefault((x.untyped_storage().data_ptr(), x.device), x)
    return list(seen.values())
