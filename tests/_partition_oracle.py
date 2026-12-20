"""The train/val/test partition rules the Python owners ran before they were deleted, written out
in plain Python: the oracle `partition_records` is held to. The test side is carved first, from the
tail, then validation from the remainder; groups keep their first-seen order."""

from collections.abc import Callable, Hashable, Sequence


def split_index(items: Sequence, validation_split: float) -> tuple[list, list]:
    seq = list(items)
    n = len(seq)
    if n == 0:
        return [], []
    if validation_split <= 0.0:
        return seq, []
    if n == 1:
        raise ValueError("cannot form a non-overlapping train/val split from a single item")
    n_val = min(max(1, round(n * validation_split)), n - 1)
    return seq[:-n_val], seq[-n_val:]


def split_index_three_way(
    items: Sequence, validation_split: float, test_split: float
) -> tuple[list, list, list]:
    seq = list(items)
    n = len(seq)
    if n == 0:
        return [], [], []
    if test_split <= 0.0:
        train, val = split_index(seq, validation_split)
        return train, val, []
    minimum = 3 if validation_split > 0 else 2
    if n < minimum:
        raise ValueError(f"cannot form a non-overlapping split of {n} item(s): {minimum} needed")
    n_test = min(max(1, round(n * test_split)), n - minimum + 1)
    train, val = split_index(seq[:-n_test], validation_split)
    return train, val, seq[-n_test:]


def split_grouped(
    items: Sequence, validation_split: float, test_split: float, key: Callable[[object], Hashable]
) -> tuple[list, list, list]:
    """`split_index_three_way` over the groups of `items`; every item follows its group."""
    groups: dict[Hashable, list] = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    sides = split_index_three_way(list(groups), validation_split, test_split)
    return tuple([i for k in side for i in groups[k]] for side in sides)
