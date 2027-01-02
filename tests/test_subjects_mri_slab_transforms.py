"""``SlabToChannel`` and ``SelectMiddleSlice``: the layout of what they return."""

from __future__ import annotations

import pytest

sio = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from _layout_stage_cases import pair


def test_the_slices_of_a_slab_become_channels():
    s = pair((1, 5, 4, 3))
    out = sio.SlabToChannel()(s)
    for key in ("input", "target"):
        assert torch.equal(out[key].data, s[key].data.permute(3, 1, 2, 0))


def test_only_the_included_image_is_flattened():
    out = sio.SlabToChannel(include=["input"])(pair((1, 5, 4, 3)))
    assert out["input"].shape == (3, 5, 4, 1) and out["target"].shape == (1, 5, 4, 3)


def test_the_target_keeps_its_middle_slice():
    s = pair((1, 5, 4, 3))
    out = sio.SelectMiddleSlice()(s)
    assert torch.equal(out["target"].data, s["target"].data[..., 1:2])
    assert torch.equal(out["input"].data, s["input"].data)


@pytest.mark.parametrize("name", ["SlabToChannel", "SelectMiddleSlice"])
def test_include_and_exclude_together_are_refused(name):
    with pytest.raises(ValueError, match="cannot both be specified"):
        getattr(sio, name)(exclude=["mask"])
