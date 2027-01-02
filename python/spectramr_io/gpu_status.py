"""The per-device status of the device stages: data checks that cannot raise or warn without a sync.

A host stage raises on some data (an empty slice, a constant item, an ACS band filling the line
budget) and warns on other data while it carries on (RescaleIntensity's empty mask or constant
item). On the device either would wait for the GPU, so a stage writes one ``int32`` code per item:
0 when the host would have passed, a positive code where it raises, a negative code where it
warns. One kernel of the launcher folds them into the device's status record on the current
stream, with no sync. The record is int32 x 20, two halves of ``[flag, op, item, code, call, pad,
aux]`` (the item's two float64 aux slots at byte 24 of a half):
- the first half holds the first error since the last check;
- the second half holds the first warning since the last check, so a warning never masks an
  error.
:func:`landed` then starts an async copy of the record into pinned host memory and records an event.

Each stream has its own record. A record is folded into, copied and cleared on its stream alone, so
these happen in call order with no event between streams: a clear cannot erase an error a prefetch
stream folded meanwhile, and no stream waits for another.

Threads: one thread folds into a stream's record at a time; :func:`check` may run on any other. It
clears a half only while that half still holds the call it read, so what was folded since stays. The
pinned copy is read, and queued again, under one lock.

:func:`check` handles both halves:
- it emits the warning half as the host's ``RuntimeWarning``, once;
- it raises the error half as ``ValueError``, naming the op and the item (its ``file_id`` when the
  call gave one), in the text the blocking ``DeviceBatch.check()`` gives: the stage's message,
  formatted from the record's aux, the item's options and the call's image key kept by
  :func:`reserve`.

``check(block=False)`` reads the pinned copy only once its event has completed
(``event.query()``), so a loop that already waits on a copy event (a prefetcher) checks for free.
``check()`` waits for the event, a D2H of 80 bytes. A half that was raised or warned is cleared.

:func:`take` moves the current stream's record into a :class:`Taken`, so work issued for one batch
is checked with that batch: a prefetched batch's error is not raised for the batch before it.
"""

from __future__ import annotations

import itertools
import threading
from collections import OrderedDict
from typing import Any

from spectramr_io import _native, dispatch

_OPS: list[str] = []  # op id - 1 -> stage name
_KEPT = 256  # calls whose context is kept, of the ops whose text reads it
# call id -> (item ids, item option dicts, image key), host memory only (last _KEPT)
_CALLS: OrderedDict[int, tuple[tuple[str, ...], tuple[dict, ...], str]] = OrderedDict()
#: Options that hold whole arrays: no text reads them, and keeping one keeps its batch's memory.
_VOXELS = frozenset({"input_arrays", "image_arrays"})
_HALF = 10  # int32 per record half: [flag, op, item, code, call, pad, aux0 (2), aux1 (2)]
# (device, stream handle) -> (record, pinned copy, event, stream); the stream is held so that its
# handle stays its own
_BUF: dict[tuple[Any, int], tuple[Any, Any, Any, Any]] = {}
_NEXT = itertools.count(1)  # next() is one step for every thread
#: Held while a pinned copy is queued with its event, and while one is read.
_LOCK = threading.RLock()


def _buffer(device: Any) -> tuple[Any, Any, Any, Any]:
    """The record of ``device``'s current stream."""
    import torch

    device = dispatch.device_of(device=device, op="gpu_status")
    stream = torch.cuda.current_stream(device)
    key = (device, stream.cuda_stream)
    with _LOCK:
        if key not in _BUF:
            rec = torch.zeros(2 * _HALF, dtype=torch.int32, device=device)
            host = torch.zeros(2 * _HALF, dtype=torch.int32, pin_memory=True)
            _BUF[key] = (rec, host, torch.cuda.Event(), stream)
            # CUDA loads a kernel at its first use and waits for every stream then: do it here.
            _clear(_BUF[key], (0, 0))
        return _BUF[key]


def _kind(name: str) -> str:
    """The namespace of op ``name``: ``"masks"`` (``masks:<family>``), ``"degrade"``
    (``<source>/<axis>``) or ``"stage"`` (a Subject stage)."""
    if name.startswith("masks:"):
        return "masks"
    return "degrade" if "/" in name else "stage"


def _uses_call(name: str) -> bool:
    """Whether op ``name``'s text reads its call's item ids, options or image key. Only these
    calls are kept: a degrade op or a mask budget passes none and must not push one out."""
    return _kind(name) == "stage" or name == "masks:family"


def item_id(ids: tuple[str, ...], k: int) -> str:
    """Item ``k``'s name in a status text: its id, or its position when the call gave none."""
    return ids[k] if k < len(ids) else f"item {k}"


def reasons(name: str) -> list[tuple[int, int, str]]:
    """Op ``name``'s status code ranges ``(lo, hi, reason)``: a Subject stage, or
    ``"<source>/<axis>"`` for a degrade op (from the degrade table, ``gpu_degrade_reasons``)."""
    if _kind(name) == "degrade":
        source, axis = name.split("/", 1)
        if not hasattr(_native, "gpu_degrade_reasons"):
            raise NotImplementedError(f"{name}: this build has no degrade status reasons")
        return [(c, c, why) for c, why in _native.gpu_degrade_reasons(source, axis)]
    return list(_native.gpu_stage_reasons(name))


def reason(name: str, code: int) -> str:
    """The reason for status ``code`` of op ``name``; a code outside every range raises."""
    if _kind(name) != "degrade":
        return _native.gpu_stage_reason(name, code)
    for lo, hi, why in reasons(name):
        if lo <= code <= hi:
            return why
    raise ValueError(f"{name}: status code {code} is in none of the op's reason ranges")


def forget(call: int, device: Any) -> None:
    """Clear each half of a record on ``device`` that holds call ``call``'s error or warning
    (raised or warned elsewhere)."""
    import torch

    device = dispatch.device_of(device=device, op="gpu_status.forget")
    for (dev, _), record in list(_BUF.items()):
        if dev == device:
            with torch.cuda.stream(record[3]):
                _clear(record, (call, call))


def _clear(record: tuple, calls: tuple[int, int]) -> None:
    """Clear each half of ``record`` that holds its entry of ``calls``, on the record's stream,
    which is the current one."""
    import torch

    rec, *_ = record
    halves = rec.view(2, _HALF)
    held = torch.stack([halves[k, 4] == call for k, call in enumerate(calls)])
    rec.copy_(torch.where(held[:, None], 0, halves).view(-1))
    _land(record)


def _land(record: tuple) -> None:
    """Queue the pinned copy of ``record`` on its stream, the current one, and mark its end."""
    rec, host, event, stream = record
    with _LOCK:  # between the two, a reader would take the last copy's event for this one's
        host.copy_(rec, non_blocking=True)
        event.record(stream)


def reserve(
    name: str, ids: tuple[str, ...], device: Any, items: tuple[dict, ...] = (), image: str = "input"
) -> tuple[Any, int, int]:
    """``(record tensor, op id, call id)`` for one stage call on ``device``; the binding checks
    the tensor and folds into it.

    The Subject launcher folds the call's status into the record with one kernel; then
    :func:`landed` starts the pinned copy. Nothing here touches the device.
    """
    if name not in _OPS:
        _OPS.append(name)
    call = next(_NEXT)
    if _uses_call(name):
        kept = tuple({k: v for k, v in o.items() if k not in _VOXELS} for o in items)
        _CALLS[call] = (tuple(ids), kept, image)
        while len(_CALLS) > _KEPT:
            _CALLS.popitem(last=False)
    return _buffer(device)[0], _OPS.index(name) + 1, call


def landed(device: Any) -> None:
    """Start the async copy of the current stream's record to pinned memory and record its event."""
    _land(_buffer(device))


class Taken:
    """The status one stream's record held when :func:`take` took it."""

    def __init__(self, words: Any, event: Any) -> None:
        self._words, self._event = words, event

    def ready(self) -> bool:
        """Whether :meth:`check` would not wait."""
        return self._event.query()

    def check(self) -> None:
        """:func:`check` for this status alone; waits for its copy."""
        self._event.synchronize()
        found = _read(self._words)
        if found is not None:
            _report([found])


def take(device: Any) -> Taken:
    """The record of ``device``'s current stream, which is left clear for the next batch. Two
    copies of 80 bytes and a clear on that stream; nothing waits."""
    import torch

    rec, _, _, stream = _buffer(device)
    words = torch.empty(2 * _HALF, dtype=torch.int32, pin_memory=True)
    words.copy_(rec, non_blocking=True)
    rec.zero_()
    landed(device)
    done = torch.cuda.Event()
    done.record(stream)
    return Taken(words, done)


def _text(half: list[int], aux: tuple[float, float]) -> str:
    """The host's text for one record half ``[flag, op, item, code, call, ...]``. When the
    text reads the call's context and that was dropped (more than ``_KEPT`` such calls ago), it
    says so instead of passing defaults off as the call's."""
    _, op, item, code, call = half[:5]
    name = _OPS[op - 1]
    ids, items, image = _CALLS.get(call, ((), (), "input"))
    who = item_id(ids, item)
    kind = _kind(name)
    if kind == "masks":  # the device masks, which ``masks._family`` words
        from spectramr_io.masks import _family

        text = _family.message(name, code, who, aux, items)
    elif kind == "stage":  # the text DeviceBatch.check() raises or warns
        opts = items[item] if item < len(items) else None
        text = _native.gpu_stage_message(name, code, who, aux, opts, image=image)
    else:
        text = f"{name}: {who} (batch item {item}): {reason(name, code)}"
    if call in _CALLS or not _uses_call(name):
        return text
    return (
        f"{text} [call {call} is older than the last {_KEPT} calls kept: any item ids, "
        "options and image key it gave were dropped; check more often to have them named]"
    )


def _read(host: Any) -> tuple | None:
    """``(error half, its aux, warning half, its aux)`` of a landed record, None when clear."""
    import torch

    words = host.tolist()
    if not (words[0] or words[_HALF]):
        return None
    aux = host.view(2, _HALF)[:, 6:].contiguous().view(torch.float64).tolist()
    return words[:_HALF], tuple(aux[0]), words[_HALF:], tuple(aux[1])


def _report(found: list[tuple]) -> None:
    """Warn the warnings of ``found``, then raise its errors, each in call order."""
    import warnings

    for _, warn, aux in sorted((w[4], w, a) for _, _, w, a in found if w[0]):
        warnings.warn(_text(warn, aux), RuntimeWarning, stacklevel=3)
    errors = sorted((e[4], e, a) for e, a, _, _ in found if e[0])
    if errors:
        raise ValueError("; ".join(_text(e, a) for _, e, a in errors))


def check(device: Any = None, *, block: bool = True) -> None:
    """Warn the first recorded warning and raise the first recorded error on ``device`` (every
    device when ``None``), those of several streams in call order. A warning is the host's
    ``RuntimeWarning`` text and does not raise."""
    import torch

    if device is not None:
        device = dispatch.device_of(device=device, op="gpu_status.check")
    found = []
    for (dev, _), (rec, host, event, stream) in list(_BUF.items()):
        if device is not None and dev != device:
            continue
        if block:
            event.synchronize()
        with _LOCK:
            if block:
                event.synchronize()  # returns at once unless the copy was queued again
            elif not event.query():
                continue
            held = _read(host)
            if held is None:
                continue
            found.append(held)
            with torch.cuda.stream(stream):
                _clear((rec, host, event, stream), (held[0][4], held[2][4]))
    _report(found)
