"""``_EnsureMinimumSpatialSize`` pads what is too small and nothing else."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _layout_stage_cases import pair


def test_a_short_axis_is_padded_with_zeros():
    s = pair((1, 4, 8, 3))
    out = sio._EnsureMinimumSpatialSize((6, 5))(s)
    assert out["input"].shape == (1, 6, 8, 3)
    assert torch.equal(out["input"].data[:, 1:5], s["input"].data)
    assert not out["input"].data[:, [0, 5]].any()


def test_a_large_enough_image_is_unchanged():
    s = pair()
    out = sio._EnsureMinimumSpatialSize((8, 8, 6))(s)
    assert torch.equal(out["input"].data, s["input"].data)


def test_a_fractional_size_is_refused():
    with pytest.raises(TypeError, match="integer"):
        sio._EnsureMinimumSpatialSize((8.5, 8, 1))(pair())
