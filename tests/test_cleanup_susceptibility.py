"""``cleanup.estimate_susceptibility`` recovers a known field from a pair distorted by it."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _spatial_device import device
from _spatial_phantom import DEVICES, grid, head
from spectramr_io.cleanup import estimate_susceptibility, unwarp

AT = grid((64, 80, 40), (3.0, 2.5, 4.0))


def truth_field():
    """Voxels of shift along y: two smooth bumps, as above the sinuses and by an ear canal."""
    x, y, z = np.meshgrid(*[np.arange(n, dtype=float) for n in AT.size], indexing="ij")

    def bump(cx, cy, cz, r):
        return np.exp(-(((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / r**2))

    return 5.0 * bump(32, 60, 14, 14) - 3.0 * bump(16, 30, 20, 11)


def distorted(image, h):
    """The acquisition with field ``h`` along y: a point at ``y`` lands at ``y + h`` and its
    intensity is spread by ``1 / (1 + h')``."""
    y = np.arange(image.shape[1], dtype=float)
    rate = 1 + np.gradient(h, axis=1)
    assert rate.min() > 0.3
    out = np.zeros_like(image)
    for i in range(image.shape[0]):
        for k in range(image.shape[2]):
            lands = y + h[i, :, k]
            out[i, :, k] = np.interp(y, lands, image[i, :, k] / rate[i, :, k])
    return torch.tensor(out, dtype=torch.float32)


def case():
    image, brain = head(AT)
    h = truth_field()
    return (
        image,
        brain,
        torch.tensor(h, dtype=torch.float32),
        distorted(image.numpy(), h),
        distorted(image.numpy(), -h),
    )


def rms(a, b, mask) -> float:
    return float((a.cpu() - b)[mask].square().mean().sqrt())


@pytest.mark.parametrize("where", DEVICES)
def test_recovers_the_field_and_the_image(where) -> None:
    image, brain, h, up, down = case()
    dev = device(where)
    got = estimate_susceptibility(up.to(dev), down.to(dev), axis=1)
    assert rms(torch.zeros_like(h), h, brain) > 0.9
    assert rms(got.field, h, brain) < 0.25
    assert rms(got.image, image, brain) < 0.35 * rms(0.5 * (up + down), image, brain)
    again = estimate_susceptibility(up.to(dev), down.to(dev), axis=1)
    assert torch.equal(got.field, again.field)
    torch.testing.assert_close(unwarp(up.to(dev), got.field, axis=1), got.up)
    torch.testing.assert_close(unwarp(down.to(dev), got.field, axis=1, polarity=-1), got.down)


def test_another_axis_and_leading_axes() -> None:
    _, brain, h, up, down = case()
    got = estimate_susceptibility(up.transpose(0, 1), down.transpose(0, 1), axis=0)
    assert rms(got.field.transpose(0, 1), h, brain) < 0.25
    stack = torch.stack((up, up))
    moved = unwarp(stack.transpose(1, 2), got.field, axis=0)
    torch.testing.assert_close(moved[1], got.up)


def test_refusals() -> None:
    x = torch.rand((8, 8, 8))
    with pytest.raises(ValueError, match="axis"):
        estimate_susceptibility(x, x, axis=3)
    with pytest.raises(ValueError, match="one shape"):
        estimate_susceptibility(x, x[:6], axis=0)
    with pytest.raises(ValueError, match="polarity"):
        unwarp(x, x, axis=0, polarity=0)
    with pytest.raises(ValueError, match="does not match"):
        unwarp(x, x[:6], axis=0)
