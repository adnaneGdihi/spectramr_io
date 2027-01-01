"""Where a seeded patch-queue stream stands after n patches, from the per-subject patch counts
alone, without loading a subject."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

__all__ = ["FillStart", "locate"]


@dataclass(frozen=True)
class FillStart:
    """The queue state just before the refill that holds the target patch.

    ``pass_index`` is -1 before the first pass; ``position`` counts the subjects of
    that pass already drawn; ``carry`` is the number of patches the last drawn subject
    still owes (``tio.Queue``'s incomplete subject); ``skip`` is how many patches of
    this refill were already served.
    """

    fill: int
    pass_index: int
    position: int
    carry: int
    skip: int


def locate(
    target: int,
    *,
    max_length: int,
    num_subjects: int,
    counts: Sequence[int],
    order_of: Callable[[int], list[int]],
) -> FillStart:
    """Replay ``tio.Queue._fill``'s bookkeeping until the refill holding patch ``target``.

    Args:
        target: patches served before the one to serve next.
        max_length: the queue's ``max_length``.
        num_subjects: subjects per pass (``tio.Queue.num_subjects``).
        counts: patches drawn per subject, by dataset index.
        order_of: the dataset indices of pass ``p``.
    """
    served, fill, pass_index, position, carry = 0, 0, -1, num_subjects, 0
    order: list[int] = []
    while True:
        start = (pass_index, position, carry)
        size, carry = carry, 0
        while True:
            if position >= num_subjects:
                pass_index, position = pass_index + 1, 0
                order = order_of(pass_index)
            count = counts[order[position]]
            position += 1
            free = max_length - size
            if free < count:
                carry = count - free
            size += min(count, free)
            if size >= max_length or position >= num_subjects:
                break
        if size <= 0:
            raise ValueError("a queue refill drew no patch: every subject has 0 samples")
        if served + size > target:
            return FillStart(fill, *start, skip=target - served)
        served += size
        fill += 1
