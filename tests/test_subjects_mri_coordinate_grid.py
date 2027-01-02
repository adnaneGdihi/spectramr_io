"""``CoordinateGridTransform``: normalised and index coordinates of the input's voxels."""

from __future__ import annotations

from _mri_simple import GPU, assert_device_matches, sio, subject, torch


def test_the_grid_is_the_inputs():
    out = sio.CoordinateGridTransform()(subject())
    assert out["coords"].shape == (1, 3, 12, 10, 6)
    assert tuple(out["coord_resolution"]) == (12, 10, 6)
    assert torch.equal(out["coords"][0, 0, :, 0, 0], torch.linspace(-1, 1, 12))
    chained = sio.Compose([sio.CoordinateGridTransform()])(subject())
    assert torch.equal(chained["coords"], out["coords"])
    index = sio.CoordinateGridTransform(normalize=False, include_batch_dim=False)(subject())
    assert index["coords"][:, 7, 4, 2].tolist() == [7.0, 4.0, 2.0]


def test_disabled_or_without_an_input_it_adds_nothing():
    assert "coords" not in sio.CoordinateGridTransform(enabled=False)(subject())
    only_target = sio.Subject(target=subject()["target"])
    assert "coords" not in sio.CoordinateGridTransform()(only_target)


@GPU
def test_the_device_writes_the_hosts_grid():
    assert_device_matches(sio.CoordinateGridTransform(), subject())
