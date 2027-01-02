"""``NoiseGateTransform`` from ``sio``."""

from __future__ import annotations

import pytest
from _mri_physics import GPU, alone_and_in_compose, assert_device_matches, rand, sio, subject, torch

STAGE = sio.NoiseGateTransform(("input", "target"), 20.0, 0.5)


def _subject():
    return subject(input=rand(1, 16, 12, 3), target=rand(1, 16, 12, 3, seed=1))


def test_the_background_is_replaced():
    out = alone_and_in_compose(STAGE, _subject)
    x = _subject()["input"].data
    floor = x.abs().flatten().kthvalue(int(0.2 * x.numel())).values
    assert torch.equal(out["input"].data, torch.where(x.abs() > floor, x, 0.5))


def test_no_image_is_refused():
    with pytest.raises(ValueError):
        sio.NoiseGateTransform(())


def test_a_missing_image_is_refused():
    with pytest.raises(KeyError, match="NoiseGateTransform gates 'pd'"):
        sio.NoiseGateTransform(("pd",))(_subject())


@GPU
def test_cuda():
    assert_device_matches(STAGE, _subject, 0.0, ("input", "target"))
