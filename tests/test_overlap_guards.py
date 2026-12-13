"""Every binding that writes ``out`` while reading another array refuses an ``out`` over that array.

``np.frombuffer`` over an input's buffer gets past rust-numpy's borrow tracker, so without the
binding's own check the kernel would hold an aliased ``&[T]`` and ``&mut [T]``.
"""

from __future__ import annotations

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io")


def _over(x: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """A writable array of ``shape`` over the start of ``x``'s buffer."""
    n = int(np.prod(shape))
    return np.frombuffer(x.data, dtype=x.dtype)[:n].reshape(shape)


def _poisson_disc():
    allowed = np.ones((4, 4), bool)
    native.masks.poisson_disc_into(allowed, 1.0, _over(allowed, (1, 4, 4)), 0)


def _poisson_masks():
    support = np.ones((4, 4), bool)
    native.masks.poisson_masks_into(support, np.zeros((4, 4), bool), 1, 1.0, _over(support, (1, 4, 4)), 0)


def _rep_m1():
    grid = np.zeros((4, 4), np.uint8)
    native.masks.rep_trajectory_m1_into(
        "golden_radial", grid, np.zeros((4, 4), np.uint8), 1, _over(grid, (4, 4))
    )


def _sle_budget():
    allowed = np.ones((4, 4), np.uint8)
    batches = [(np.zeros((16, 3, 2), np.float32), np.zeros((16, 2), np.uint8))]
    native.masks.sle_budget_mask_into(4, batches, 16, _over(allowed, (4, 4)), allowed=allowed)


def _aggregate_paste():
    batch = np.zeros((1, 1, 2, 2, 2), np.float32)
    native.plane_aggregate_paste(
        _over(batch, (1, 2, 2, 2)), batch, [[0, 0, 0, 2, 2, 2]], [0, 0, 0], False
    )


def _aggregate_add():
    batch = np.zeros((1, 1, 2, 2, 2), np.float32)
    mask = np.zeros((1, 2, 2, 2), np.float32)
    native.plane_aggregate_add(_over(batch, (1, 2, 2, 2)), mask, batch, [[0, 0, 0, 2, 2, 2]])


@pytest.mark.parametrize(
    "call",
    [_poisson_disc, _poisson_masks, _rep_m1, _sle_budget, _aggregate_paste, _aggregate_add],
    ids=lambda f: f.__name__.lstrip("_"),
)
def test_an_output_over_an_input_raises(call):
    with pytest.raises(ValueError, match="overlap"):
        call()
