"""The per-device error status of the device stages: data checks that cannot raise without a sync.

A host stage raises on some data (an empty slice, a constant item, an ACS band filling the line
budget). On the device that would wait for the GPU, so a stage writes one ``int32`` code per item
(0: the host would have passed) and :func:`record` folds the first failure into the device's
status record ``[failed, op, item, code, call]`` with torch ops on the current stream: no sync.
Each fold also starts an async copy of the record into pinned host memory and records an event.

:func:`check` raises ``ValueError`` naming the op, the item (its ``file_id`` when the call gave
one) and the reason. ``check(block=False)`` reads the pinned copy only once its event has
completed (``event.query()``), so a loop that already waits on a copy event (a prefetcher) checks
for free; ``check()`` waits for the event, a D2H of 20 bytes. A raised record is cleared.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from spectramr_io import _native

_OPS: list[str] = []  # op id - 1 -> stage name
_CALLS: OrderedDict[int, tuple[str, ...]] = OrderedDict()  # call id -> item ids (last 256)
_BUF: dict[Any, tuple[Any, Any, Any]] = {}  # device -> (record, pinned copy, event)
_NEXT = [1]


def _buffer(device: Any) -> tuple[Any, Any, Any]:
    import torch

    if device not in _BUF:
        rec = torch.zeros(5, dtype=torch.int32, device=device)
        host = torch.zeros(5, dtype=torch.int32, pin_memory=True)
        _BUF[device] = (rec, host, torch.cuda.Event())
    return _BUF[device]


def reasons(name: str) -> dict[int, str]:
    """Stage ``name``'s status codes and their reasons (its op description's)."""
    return dict(_native.gpu_stage_reasons(name))


def forget(call: int, device: Any) -> None:
    """Clear the record on ``device`` if it holds call ``call``'s failure (raised elsewhere)."""
    import torch

    if device in _BUF:
        rec, host, event = _BUF[device]
        rec.copy_(torch.where(rec[4] == call, torch.zeros_like(rec), rec))
        host.copy_(rec, non_blocking=True)
        event.record(torch.cuda.current_stream(device))


def record(name: str, status: Any, ids: tuple[str, ...] = ()) -> int:
    """Fold the first failed item of ``status`` (``int32 (B,)`` on the device) into the record."""
    import torch

    if name not in _OPS:
        _OPS.append(name)
    call = _NEXT[0]
    _NEXT[0] += 1
    _CALLS[call] = tuple(ids)
    while len(_CALLS) > 256:
        _CALLS.popitem(last=False)
    rec, host, event = _buffer(status.device)
    bad = status != 0
    k = bad.to(torch.int32).argmax().reshape(1)
    one = torch.ones(1, dtype=torch.int32, device=status.device)
    new = torch.cat([one, one * (_OPS.index(name) + 1), k.to(torch.int32),
                     status.index_select(0, k), one * call])  # fmt: skip
    keep = (rec[0] != 0) | ~bad.any()
    rec.copy_(torch.where(keep, rec, new))
    host.copy_(rec, non_blocking=True)
    event.record(torch.cuda.current_stream(status.device))
    return call


def check(device: Any = None, *, block: bool = True) -> None:
    """Raise the first recorded failure on ``device`` (every device when ``None``)."""
    for dev, (rec, host, event) in list(_BUF.items()):
        if device is not None and dev != device:
            continue
        if block:
            event.synchronize()
        elif not event.query():
            continue
        failed, op, item, code, call = (int(v) for v in host.tolist())
        if not failed:
            continue
        rec.zero_()
        host.zero_()
        name = _OPS[op - 1]
        ids = _CALLS.get(call, ())
        who = ids[item] if item < len(ids) else f"item {item}"
        why = reasons(name).get(code, f"status {code}")
        raise ValueError(f"{name}: {who} (batch item {item}): {why}")
