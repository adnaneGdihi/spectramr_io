"""``RandomB0Distortion``: a bounded warp along one axis, the same for every image."""

from __future__ import annotations

import pytest
from _mri_simple import GPU, assert_deterministic, assert_device_matches, drawn, sio, subject, torch


def test_draws_follow_the_scope_and_the_images_move_together():
    out = assert_deterministic(sio.RandomB0Distortion(p=1.0))
    assert torch.allclose(out["target"].data, 2 * out["input"].data, atol=1e-6)
    assert sio.RandomB0Distortion().field_strength == 3.0


def test_no_displacement_and_a_closed_gate_leave_the_image():
    x = subject()["input"].data
    still = drawn(sio.RandomB0Distortion(max_displacement=0.0, p=1.0), subject())["input"].data
    assert torch.allclose(still, x, atol=1e-5)
    assert torch.equal(drawn(sio.RandomB0Distortion(p=0.0), subject())["input"].data, x)


def test_refusals():
    with pytest.raises(ValueError, match="Probability"):
        sio.RandomB0Distortion(p=1.5)
    with pytest.raises(RuntimeError, match=r"spectramr_io\.(seed|draw_scope)"):
        sio.RandomB0Distortion(p=1.0)(subject())


@GPU
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_the_device_warps_as_the_host(dtype):
    assert_device_matches(sio.RandomB0Distortion(p=1.0), subject(dtype=dtype))
