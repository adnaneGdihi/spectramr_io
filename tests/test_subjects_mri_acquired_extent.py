"""The acquired-extent stamp and the refusal of a spatial augmentation that moved it."""

from __future__ import annotations

import pytest
from _mri_simple import GPU, assert_device_matches, sio, subject


def _chain(*between):
    return sio.Compose(
        [sio.StampAcquiredExtent(), *between, sio.RefuseSpatialAugmentationOfPaddedSlice()]
    )


def test_the_stamp_is_the_grid_and_an_unmoved_one_passes():
    stamp = sio.StampAcquiredExtent()(subject())["acquired_extent"]
    assert stamp.tolist() == [0, 0, 0, 12, 10, 6]
    assert _chain()(subject())["acquired_extent"].tolist() == stamp.tolist()


def test_a_padded_slice_and_a_subject_without_a_stamp_are_refused():
    with pytest.raises(ValueError, match="zero-padded slice"):
        _chain(sio.CropOrPad((16, 13, 6)))(subject())
    with pytest.raises(ValueError, match="no 'acquired_extent' stamp"):
        sio.RefuseSpatialAugmentationOfPaddedSlice()(subject())


@pytest.mark.xfail(strict=True, reason="the native host collate takes its keys from the input")
def test_the_default_host_loader_serves_an_entry_a_stage_adds():
    data = sio.SubjectsDataset([subject(), subject()], transform=sio.StampAcquiredExtent())
    (batch,) = sio.SubjectsLoader(data, batch_size=2)
    assert "acquired_extent" in batch


@GPU
def test_the_device_stamps_and_refuses_as_the_host():
    assert_device_matches(_chain(), subject())
    with pytest.raises(ValueError, match="zero-padded slice"):
        _chain(sio.CropOrPad((16, 13, 6)))(subject().to("cuda"))
