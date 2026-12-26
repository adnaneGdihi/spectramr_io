"""``cleanup.unring`` brings a truncated phantom back towards the object it was cut from."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _spatial_device import device
from _spatial_phantom import DEVICES
from spectramr_io.cleanup import unring

N, FINE = 96, 8


def phantom():
    """``(acquired, truth)``: discs and a square drawn 8 times finer, their k-space cut to
    ``N x N``; the truth is the object averaged over each voxel."""
    at = (np.arange(N * FINE) + 0.5) / FINE
    y, x = np.meshgrid(at, at, indexing="ij")
    fine = ((y - 48.3) ** 2 + (x - 47.7) ** 2 < 36.4**2) * 1.0
    fine[((y - 40.2) ** 2 + (x - 38.9) ** 2 < 11.3**2)] = 0.4
    fine[(abs(y - 60.4) < 9.3) & (abs(x - 56.2) < 13.7)] = 1.6
    truth = fine.reshape(N, FINE, N, FINE).mean((1, 3))
    k = np.fft.fftshift(np.fft.fft2(fine))
    low = (N * FINE - N) // 2
    # The sample points of the low-resolution grid are the voxel centres.
    f = np.fft.fftshift(np.fft.fftfreq(N * FINE))[low : low + N]
    turn = np.exp(2j * np.pi * f * (FINE - 1) / 2)
    cut = k[low : low + N, low : low + N] * turn[:, None] * turn[None]
    acquired = np.fft.ifft2(np.fft.ifftshift(cut)).real / FINE**2
    return torch.tensor(acquired), torch.tensor(truth)


def rms(a, b) -> float:
    return float((a.cpu() - b).square().mean().sqrt())


def variation(a) -> float:
    return float(a.diff(dim=-1).abs().sum() + a.diff(dim=-2).abs().sum())


@pytest.mark.parametrize("where", DEVICES)
def test_removes_ringing(where) -> None:
    acquired, truth = phantom()
    got = unring(acquired.to(device(where)), axes=(-2, -1))
    # Oscillation in a flat part of the large disc next to its edges.
    flat = slice(18, 28), slice(36, 60)
    assert float((got.cpu() - 1)[flat].std()) < 0.3 * float((acquired - 1)[flat].std())
    assert rms(got, truth) < 0.5 * rms(acquired, truth)
    assert variation(got) < 0.8 * variation(acquired)


def test_stack_axes_and_complex() -> None:
    acquired = phantom()[0].float()
    plane = unring(acquired, axes=(-2, -1))
    stack = torch.stack((acquired, 2 * acquired), -1)  # (X, Y, Z)
    got = unring(stack, axes=(0, 1))
    torch.testing.assert_close(got[..., 0], plane, atol=1e-3, rtol=0)  # near-ties may flip
    torch.testing.assert_close(got[..., 1], 2 * plane, atol=2e-3, rtol=0)
    turned = unring(acquired * np.exp(0.7j), axes=(-2, -1))
    assert float((turned.abs() - plane.abs()).abs().mean()) < 2e-3  # Nyquist is complex here


def test_leaves_a_flat_image_alone() -> None:
    flat = torch.full((32, 40), 3.0)
    torch.testing.assert_close(unring(flat, axes=(0, 1)), flat)


def test_refusals() -> None:
    x = torch.zeros((16, 16))
    with pytest.raises(ValueError, match="two different axes"):
        unring(x, axes=(0, -2))
    with pytest.raises(ValueError, match="window"):
        unring(x, axes=(0, 1), window=(0, 3))
    with pytest.raises(ValueError, match="voxels"):
        unring(x[:4], axes=(0, 1))
    with pytest.raises(ValueError, match="floating-point or complex"):
        unring(x.long(), axes=(0, 1))
