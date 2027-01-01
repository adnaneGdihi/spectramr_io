"""Samplers that can start the next epoch part way through."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice

from torch.utils.data import SequentialSampler

__all__ = ["ResumableSequentialSampler", "SkipOnceMixin"]


class SkipOnceMixin:
    """Drop the first ``n`` indices of the next epoch only; the epoch after is whole."""

    _skip_next: int = 0
    _take_next: int | None = None

    def skip_next_epoch(self, samples: int, take: int | None = None) -> None:
        """Make the next ``__iter__`` start ``samples`` indices into its epoch order, and serve
        ``take`` of them (``None``: the rest)."""
        samples, size = int(samples), len(self)  # type: ignore[arg-type]
        if not 0 <= samples <= size:
            raise ValueError(f"cannot skip {samples} of an epoch of {size} samples")
        self._skip_next, self._take_next = samples, take

    def _skipped(self, order: Iterator[int]) -> Iterator[int]:
        skip, take = self._skip_next, self._take_next
        self._skip_next, self._take_next = 0, None
        if take is not None:
            return islice(order, skip, skip + take)
        return islice(order, skip, None) if skip else order


class ResumableSequentialSampler(SkipOnceMixin, SequentialSampler):
    """In-order indices that can start the next epoch mid-way: a patch queue's outer loader.

    The queue ignores the index; the skip only shortens the resumed epoch, so its
    boundary falls where the uninterrupted run's did.
    """

    def __iter__(self) -> Iterator[int]:
        return self._skipped(iter(super().__iter__()))
