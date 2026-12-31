"""How much memory the sum over the cells of a play (``method="cells"``) may take, on CUDA and on the CPU.

A play keeps the amplitudes of every state in every cell it follows, 48 bytes for each pair. A patient who turns, or a B1
map, gives each cell amplitudes of its own: 256 x 256 pixels of a brain then ask for many GiB. On CUDA the cells go in as many
shares as fit, one after the other; on the CPU, which always takes them in blocks, fewer threads hold fewer blocks. The samples
of the shares add up to those of one play, to rounding.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from spectramr_io import _native

__all__ = ["play_memory"]

#: Bytes of the amplitudes, now and in the next period, of one state in one cell.
PAIR = 48
#: Bytes of the coefficients of one layer in one cell.
_COEF = 16
FREE = "the device has free"
#: Cells of a block of the CPU, ``UNIT_CELLS`` of ``kernels/sequence``, which takes whole rows.
_UNIT_CELLS = 2048
#: The fewest cells of a share.
_LEAST = 256
#: What a play that did not fit takes at most: of the free device memory, and of what it asked for before.
_OF_FREE, _OF_ASKED = 0.8, 0.5
_LIMIT: ContextVar[int | None] = ContextVar("play_memory", default=None)

#: ``(cells at, (tissue rep, tissue of each cell) or None)`` of a share.
Share = tuple[Any, tuple[Any, Any] | None]


@contextmanager
def play_memory(gib: float | None) -> Generator[None]:
    """Within it, ``play`` and what is built on it keep amplitudes and workspace of at most ``gib`` GiB. ``None``, the default
    outside, is automatic: a play takes all its cells at once, and in shares only where the device has no room for that.
    The maps, the tables and the samples come on top. Only plays by cells follow it."""
    if gib is not None and (
        isinstance(gib, bool) or not isinstance(gib, (int, float)) or not 0 < gib < math.inf
    ):
        raise ValueError(f"play_memory: gib must be a positive number or None, got {gib!r}")
    token = _LIMIT.set(None if gib is None else int(gib * 2**30))
    try:
        yield
    finally:
        _LIMIT.reset(token)


def threads_within(
    held: int, width: int, height: int, samples: int, threads: int | None
) -> int | None:
    """The threads of a CPU play of ``held`` states and ``samples`` complex values whose blocks stay within the limit."""
    limit = _LIMIT.get()
    if limit is None:
        return threads
    rows = -(-_UNIT_CELLS // width)
    block = PAIR * held * rows * width
    sums = 8 * samples * -(-height // rows)  # one for each block, added in order
    most = (limit - sums) // block
    if most < 1:
        raise refusal(held, rows * width, sums + block, "play_memory allows")
    return min(most, _native.resolve_threads(threads))


def refusal(held: int, cells: int, need: int, what: str = FREE) -> ValueError:
    """What a play is refused with that asked for ``need`` bytes, more than ``what``."""
    return ValueError(
        f"play: {held} states of {cells} cells need {need / 2**30:.3g} GiB for their amplitudes and workspace, more than {what}; "
        "raise min_amplitude, or play an object that turns less often"
    )


def _cut(at: Any, same: tuple[Any, Any] | None, most: int) -> list[Share]:
    """The occupied cells ``at`` in shares that follow at most ``most`` cells, or tissues where cells share them."""
    import torch

    if same is None:
        return [(part, None) for part in at.split(most)]
    rep, of = same
    order = torch.argsort(of, stable=True)
    at, of = at[order], of[order].contiguous()
    first = torch.arange(0, len(rep), most, dtype=of.dtype, device=of.device)
    ends = [*torch.searchsorted(of, first).tolist(), len(of)]
    return [
        (at[a:b], (part, of[a:b] - i * most))
        for i, (part, a, b) in enumerate(zip(rep.split(most), ends[:-1], ends[1:], strict=True))
    ]


def shares(
    at: Any,
    same: tuple[Any, Any] | None,
    held: int,
    layers: int,
    work: Callable[[int], int],
    allocate: Callable[[int, int], Any],
) -> tuple[list[Share], Any]:
    """``(shares, buffers)`` of a CUDA play: ``allocate(cells followed, bytes of work)`` gives buffers for the largest share. ``layers``
    amplitudes are held at once besides those of the next period; ``work`` tells the workspace of so many occupied cells."""
    import torch

    evolved = len(at) if same is None else len(same[0])
    each = (layers + 1) * (PAIR // 2 * held + _COEF)
    budget = given = _LIMIT.get()
    what = FREE if given is None else "play_memory allows"
    while True:
        most = evolved if budget is None else min(evolved, max(budget // each, _LEAST))
        while True:
            parts = [(at, same)] if most >= evolved else _cut(at, same, most)
            space = max(work(len(part)) for part, _ in parts)
            need = most * each + space
            if budget is None or need <= budget:
                break
            if most <= _LEAST:
                raise refusal(held, most, need, what)
            most = max(_LEAST, most * 3 // 4)
        try:
            return parts, allocate(most, space)
        except torch.cuda.OutOfMemoryError as e:
            if given is not None or most <= _LEAST:
                raise refusal(held, most, need) from e
        free = torch.cuda.mem_get_info(at.device)[0] + torch.cuda.memory_reserved(at.device)
        free -= torch.cuda.memory_allocated(at.device)
        budget = int(min(_OF_FREE * free, _OF_ASKED * need))
