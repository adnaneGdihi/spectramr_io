"""The per-device error status of the device stages: data checks that cannot raise without a sync.

A host stage raises on some data (an empty slice, a constant item, an ACS band filling the line
budget). On the device that would wait for the GPU, so a stage writes one ``int32`` code per item
(0: the host would have passed) and one kernel of the Subject launcher folds the first failure
into the device's status record ``[failed, op, item, code, call, pad, aux]`` (int32 x 10, the
item's two float64 aux slots at byte 24) on the current stream: no sync.
:func:`landed` then starts an async copy of the record into pinned host memory and records an event.

:func:`check` raises ``ValueError`` naming the op, the item (its ``file_id`` when the call gave
one) in the text the blocking ``DeviceBatch.check()`` gives: the stage's message, formatted from
the record's aux and the item's options kept by :func:`reserve`. ``check(block=False)`` reads the pinned copy only once its event has
completed (``event.query()``), so a loop that already waits on a copy event (a prefetcher) checks
for free; ``check()`` waits for the event, a D2H of 40 bytes. A raised record is cleared.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from spectramr_io import _native

_OPS: list[str] = []  # op id - 1 -> stage name
# call id -> (item ids, item option dicts), host memory only (last 256)
_CALLS: OrderedDict[int, tuple[tuple[str, ...], tuple[dict, ...]]] = OrderedDict()
_BUF: dict[Any, tuple[Any, Any, Any]] = {}  # device -> (record, pinned copy, event)
_NEXT = [1]


def _buffer(device: Any) -> tuple[Any, Any, Any]:
    import torch

    if device not in _BUF:
        rec = torch.zeros(10, dtype=torch.int32, device=device)
        host = torch.zeros(10, dtype=torch.int32, pin_memory=True)
        _BUF[device] = (rec, host, torch.cuda.Event())
    return _BUF[device]


def reasons(name: str) -> list[tuple[int, int, str]]:
    """Op ``name``'s status code ranges ``(lo, hi, reason)``: a Subject stage, or
    ``"<source>/<axis>"`` for a degrade op (from the degrade table, ``gpu_degrade_reasons``)."""
    if "/" in name:
        source, axis = name.split("/", 1)
        if not hasattr(_native, "gpu_degrade_reasons"):
            raise NotImplementedError(f"{name}: this build has no degrade status reasons")
        return [(c, c, why) for c, why in _native.gpu_degrade_reasons(source, axis)]
    return list(_native.gpu_stage_reasons(name))


def reason(name: str, code: int) -> str:
    """The reason for status ``code`` of op ``name``; a code outside every range raises."""
    if "/" not in name:
        return _native.gpu_stage_reason(name, code)
    for lo, hi, why in reasons(name):
        if lo <= code <= hi:
            return why
    raise ValueError(f"{name}: status code {code} is in none of the op's reason ranges")


def forget(call: int, device: Any) -> None:
    """Clear the record on ``device`` if it holds call ``call``'s failure (raised elsewhere)."""
    import torch

    if device in _BUF:
        rec, host, event = _BUF[device]
        rec.copy_(torch.where(rec[4] == call, torch.zeros_like(rec), rec))
        host.copy_(rec, non_blocking=True)
        event.record(torch.cuda.current_stream(device))


def reserve(
    name: str, ids: tuple[str, ...], device: Any, items: tuple[dict, ...] = ()
) -> tuple[Any, int, int]:
    """``(record tensor, op id, call id)`` for one stage call on ``device``; the binding checks
    the tensor and folds into it.

    The Subject launcher folds the call's status into the record with one kernel; then
    :func:`landed` starts the pinned copy. Nothing here touches the device.
    """
    if name not in _OPS:
        _OPS.append(name)
    call = _NEXT[0]
    _NEXT[0] += 1
    _CALLS[call] = (tuple(ids), tuple(items))
    while len(_CALLS) > 256:
        _CALLS.popitem(last=False)
    return _buffer(device)[0], _OPS.index(name) + 1, call


def landed(device: Any) -> None:
    """Start the async copy of ``device``'s record to pinned memory and record its event."""
    import torch

    rec, host, event = _buffer(device)
    host.copy_(rec, non_blocking=True)
    event.record(torch.cuda.current_stream(device))


def check(device: Any = None, *, block: bool = True) -> None:
    """Raise the first recorded failure on ``device`` (every device when ``None``)."""
    import torch

    for dev, (rec, host, event) in list(_BUF.items()):
        if device is not None and dev != device:
            continue
        if block:
            event.synchronize()
        elif not event.query():
            continue
        failed, op, item, code, call = (int(v) for v in host[:5].tolist())
        if not failed:
            continue
        aux = tuple(host[6:10].view(torch.float64).tolist())
        rec.zero_()
        host.zero_()
        name = _OPS[op - 1]
        ids, items = _CALLS.get(call, ((), ()))
        who = ids[item] if item < len(ids) else f"item {item}"
        if "/" not in name:  # a Subject stage: the text DeviceBatch.check() raises
            opts = items[item] if item < len(items) else None
            raise ValueError(_native.gpu_stage_message(name, code, who, aux, opts))
        raise ValueError(f"{name}: {who} (batch item {item}): {reason(name, code)}")
