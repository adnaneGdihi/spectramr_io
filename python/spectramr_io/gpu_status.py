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

:func:`check` handles both halves:
- it emits the warning half as the host's ``RuntimeWarning``, once;
- it raises the error half as ``ValueError``, naming the op and the item (its ``file_id`` when the
  call gave one), in the text the blocking ``DeviceBatch.check()`` gives: the stage's message,
  formatted from the record's aux, the item's options and the call's image key kept by
  :func:`reserve`.

``check(block=False)`` reads the pinned copy only once its event has completed
(``event.query()``), so a loop that already waits on a copy event (a prefetcher) checks for free.
``check()`` waits for the event, a D2H of 80 bytes. A half that was raised or warned is cleared.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from spectramr_io import _native, dispatch

_OPS: list[str] = []  # op id - 1 -> stage name
_KEPT = 256  # calls whose context is kept, of the ops whose text reads it
# call id -> (item ids, item option dicts, image key), host memory only (last _KEPT)
_CALLS: OrderedDict[int, tuple[tuple[str, ...], tuple[dict, ...], str]] = OrderedDict()
_HALF = 10  # int32 per record half: [flag, op, item, code, call, pad, aux0 (2), aux1 (2)]
_BUF: dict[Any, tuple[Any, Any, Any]] = {}  # device -> (record, pinned copy, event)
_NEXT = [1]


def _buffer(device: Any) -> tuple[Any, Any, Any]:
    import torch

    device = dispatch.device_of(device=device, op="gpu_status")
    if device not in _BUF:
        rec = torch.zeros(2 * _HALF, dtype=torch.int32, device=device)
        host = torch.zeros(2 * _HALF, dtype=torch.int32, pin_memory=True)
        _BUF[device] = (rec, host, torch.cuda.Event())
    return _BUF[device]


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
    """Clear each half of the record on ``device`` that holds call ``call``'s error or warning
    (raised or warned elsewhere)."""
    import torch

    device = dispatch.device_of(device=device, op="gpu_status.forget")
    if device in _BUF:
        rec, host, event = _BUF[device]
        halves = rec.view(2, _HALF)
        rec.copy_(torch.where(halves[:, 4:5] == call, 0, halves).view(-1))
        host.copy_(rec, non_blocking=True)
        event.record(torch.cuda.current_stream(device))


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
    call = _NEXT[0]
    _NEXT[0] += 1
    if _uses_call(name):
        _CALLS[call] = (tuple(ids), tuple(items), image)
        while len(_CALLS) > _KEPT:
            _CALLS.popitem(last=False)
    return _buffer(device)[0], _OPS.index(name) + 1, call


def landed(device: Any) -> None:
    """Start the async copy of ``device``'s record to pinned memory and record its event."""
    import torch

    rec, host, event = _buffer(device)
    host.copy_(rec, non_blocking=True)
    event.record(torch.cuda.current_stream(device))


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


def check(device: Any = None, *, block: bool = True) -> None:
    """Warn the first recorded warning and raise the first recorded error on ``device`` (every
    device when ``None``). A warning is the host's ``RuntimeWarning`` text and does not raise."""
    import warnings

    import torch

    if device is not None:
        device = dispatch.device_of(device=device, op="gpu_status.check")
    for dev, (rec, host, event) in list(_BUF.items()):
        if device is not None and dev != device:
            continue
        if block:
            event.synchronize()
        elif not event.query():
            continue
        words = host.tolist()
        if not (words[0] or words[_HALF]):
            continue
        aux = host.view(2, _HALF)[:, 6:].contiguous().view(torch.float64).tolist()
        err, warn = words[:_HALF], words[_HALF:]
        rec.zero_()
        host.zero_()
        if warn[0]:
            warnings.warn(_text(warn, tuple(aux[1])), RuntimeWarning, stacklevel=2)
        if err[0]:
            raise ValueError(_text(err, tuple(aux[0])))
