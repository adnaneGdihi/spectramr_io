"""``KSpaceTruncation``: the centred window of k-space, and the image it resamples."""

from __future__ import annotations

import pytest
from _mri_simple import GPU, assert_device_matches, sio, subject, torch


def test_kspace_is_cut_about_its_centre_and_the_grid_follows():
    data = subject(dtype=torch.complex64)
    out = sio.KSpaceTruncation((6, 4), True)(data)
    chained = sio.Compose([sio.KSpaceTruncation((6, 4), True)])(data)
    assert torch.equal(chained["input"].data, out["input"].data)
    assert torch.equal(out["input"].data, data["input"].data[:, 3:9, 3:7])
    assert out["input"].affine.diagonal().tolist() == [2.0, 2.5, 1.0, 1.0]
    assert out["native_matrix"].tolist() == [12, 10]


def test_a_constant_image_keeps_its_value():
    flat = sio.Subject(input=sio.ScalarImage(tensor=torch.full((1, 16, 16, 1), 3.0)))
    out = sio.KSpaceTruncation((8, 8), False)(flat)["input"].data
    assert out.shape == (1, 8, 8, 1)
    assert torch.allclose(out, torch.full_like(out, 3.0), atol=1e-5)


def test_refusals():
    with pytest.raises(ValueError, match="two positive integers"):
        sio.KSpaceTruncation((0, 4), True)
    with pytest.raises(ValueError):
        sio.KSpaceTruncation((13, 4), True)(subject())
    label = sio.Subject(seg=sio.LabelMap(tensor=torch.ones(1, 8, 8, 1)))
    with pytest.raises(ValueError, match="label map in the image domain"):
        sio.KSpaceTruncation((4, 4), False)(label)


@GPU
@pytest.mark.parametrize(("kspace", "tol"), [(True, 0.0), (False, 2e-6)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_the_device_cuts_and_resamples_as_the_host(kspace, tol, dtype):
    assert_device_matches(sio.KSpaceTruncation((6, 4), kspace), subject(dtype=dtype), tol)
