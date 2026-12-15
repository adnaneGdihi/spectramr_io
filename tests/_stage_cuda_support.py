"""Shared fixtures for the CUDA Subject-stage tests."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import gpu  # noqa: E402

torch = pytest.importorskip("torch")
from _device_parity import seed_specials  # noqa: E402

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
gpu_stage = None
if gpu.available():
    pass


def _kspace(shape, dtype, seed, *, holes=True, nonfinite=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g, dtype=torch.float64)
    if holes:
        x[..., 1::3, :] = 0  # undersampled lines on axis -3 (n1) of (C, n1, n2, D)
        x[..., ::4, :] = 0 if len(shape) == 5 else x[..., ::4, :]
    if nonfinite:
        x.view(-1)[7] = float("nan")
        x.view(-1)[x.numel() // 2] = float("inf")
        x.view(-1)[-5] = float("-inf")
        x.view(-1)[11] = 1e-30  # its square underflows in float32
    seed_specials(x)
    if dtype.is_complex:
        y = torch.complex(x, torch.roll(x, 1, -1)).to(dtype)
        return y
    return x.to(dtype)
