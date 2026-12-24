"""A device prefetcher: the next ``depth`` host->device copies in flight on a side stream.

``DevicePrefetcher(batches, device, depth=2, stream=None, host_keys=frozenset(),
on_device=None, background=False)``
    Iterates ``batches`` and yields them on ``device``: the copies of the next ``depth`` batches
    (``transfer.to_device`` on a side stream) are issued before batch k is yielded, so the H2D
    overlaps the consumer's work on batch k and absorbs loader jitter up to ``depth`` batches.
    ``depth`` is an int >= 1 and reads back as ``.depth``; device memory grows by ``depth``
    batches. On hand-off the current stream waits on the copy's event and every device storage
    is ``record_stream``-ed on it. The host batch is held until its copy has completed.
    An error from ``batches`` or from the move is raised in order, after every earlier batch was
    yielded, and nothing is pulled after it. Leaving the loop closes the source iterator.
    ``on_device(batch, host)`` runs on the side stream right after the copy, given the moved batch
    and the host batch it came from, and returns the batch to yield, so device transforms overlap the consumer too. Its error is raised in order, like the
    source's. A tensor it makes must be in the batch it returns.
    ``background=True`` pulls ``batches``, copies and runs ``on_device`` on one thread of its own, in
    the caller's context variables, so a slow source or a long chain costs the consumer nothing
    while a batch is ready. Order, errors, ``depth`` and the hand-off are the same.
"""

from __future__ import annotations

import contextvars
import logging
import threading
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from queue import SimpleQueue
from typing import Any

import torch

from spectramr_io.transfer import _host_keys, device_storages, to_device

__all__ = ["DevicePrefetcher"]

_log = logging.getLogger(__name__)


class DevicePrefetcher:
    """Yield ``batches`` on ``device`` with the next ``depth`` copies in flight (module doc)."""

    def __init__(
        self,
        batches: Iterable[Any],
        device: torch.device | str | int,
        depth: int = 2,
        stream: torch.cuda.Stream | None = None,
        host_keys: set[str] | frozenset[str] = frozenset(),
        on_device: Callable[[Any, Any], Any] | None = None,
        background: bool = False,
    ) -> None:
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError(f"depth={depth!r}: an int >= 1 (batches in flight) is required")
        self.batches, self.depth = batches, depth
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"DevicePrefetcher overlaps CUDA copies; {self.device} is not CUDA")
        self.stream = stream
        self.host_keys = _host_keys(host_keys)
        if on_device is not None and not callable(on_device):
            raise TypeError(f"on_device={on_device!r} is not callable")
        self.on_device = on_device
        if not isinstance(background, bool):
            raise TypeError(f"background={background!r} is not a bool")
        self.background = background

    def __len__(self) -> int:
        return len(self.batches)  # type: ignore[arg-type]

    def __iter__(self) -> Iterator[Any]:
        from spectramr_io.device_items import consumer

        side = self.stream or torch.cuda.Stream(self.device)
        with consumer():  # a loader pass created here may serve device item holes
            source = iter(self.batches)
        retired: deque[tuple[torch.cuda.Event, Any]] = deque()  # host batches until copied

        def issue() -> tuple[Any, torch.cuda.Event, Any]:
            with consumer():
                host = next(source)
            moved = to_device(host, self.device, True, side, self.host_keys)
            if self.on_device is not None:
                with torch.cuda.stream(side):
                    moved = self.on_device(moved, host)
            event = torch.cuda.Event()
            event.record(side)
            return moved, event, host

        ahead = (_Threaded if self.background else _Inline)(issue, self.depth, self.device)
        clean = False
        try:
            while (issued := ahead.take()) is not None:
                moved, event, host = issued
                del issued
                current = torch.cuda.current_stream(self.device)
                current.wait_event(event)  # a device-side wait: the DMA may still read host
                retired.append((event, host))
                del host
                while retired and retired[0][0].query():
                    retired.popleft()
                for t in device_storages(moved, self.host_keys):
                    if t.device.type == "cuda":
                        t.record_stream(current)
                ahead.refill()
                yield moved
            clean = not retired
        finally:
            ahead.close()  # its batches are held until the side stream is done
            try:
                if not clean:
                    side.synchronize()
            except RuntimeError:
                _log.warning("DevicePrefetcher: side stream failed while closing", exc_info=True)
            close = getattr(source, "close", None)
            if callable(close):
                close()


class _Inline:
    """Batches issued on the consumer's thread, ``depth`` before the first is taken."""

    def __init__(self, issue: Callable[[], Any], depth: int, device: torch.device) -> None:
        self._issue, self._ready = issue, deque[Any]()
        self._ended: Exception | None = None
        for _ in range(depth):
            self.refill()

    def refill(self) -> None:
        if self._ended is None:
            try:
                self._ready.append(self._issue())
            except Exception as exc:  # raised once every batch issued before it was yielded
                self._ended = exc

    def take(self) -> Any:
        """The next issued batch, None at the end; raises the failure that ended the source."""
        if self._ready:
            return self._ready.popleft()
        if self._ended is None or isinstance(self._ended, StopIteration):
            return None
        raise self._ended

    def close(self) -> None:
        """Nothing runs after this; the batches not taken go with the object."""


class _Threaded:
    """The same on a thread, which holds at most ``depth`` batches the consumer has not taken."""

    def __init__(self, issue: Callable[[], Any], depth: int, device: torch.device) -> None:
        self._issue, self._device = issue, device
        self._ready: SimpleQueue[Any] = SimpleQueue()
        self._room, self._closed = threading.Semaphore(depth), False
        self._thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(self._work,),
            name="spectramr_io-prefetch",
            daemon=True,
        )
        self._thread.start()

    def _work(self) -> None:
        # The current device and the grad mode are per thread.
        with torch.cuda.device(self._device), torch.no_grad():
            while self._room.acquire() and not self._closed:
                try:
                    self._ready.put(self._issue())
                except BaseException as exc:  # handed over; the consumer raises it in order
                    self._ready.put(exc)
                    return

    def refill(self) -> None:
        self._room.release()

    def take(self) -> Any:
        issued = self._ready.get()
        if not isinstance(issued, BaseException):
            return issued
        self._ready.put(issued)
        if isinstance(issued, StopIteration):
            return None
        raise issued

    def close(self) -> None:
        self._closed = True
        self._room.release()
        self._thread.join()
