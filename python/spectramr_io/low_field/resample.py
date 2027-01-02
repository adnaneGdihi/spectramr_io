"""Coarser voxels the way a scanner makes them: a smaller k-space and a window.

Area averaging gives a coarse voxel the transfer of a box, a sinc that keeps falling up to the
edge and passes signal beyond it. A scan samples a finite extent and the reconstruction windows
it: the transfer is nearly flat, then drops. The window is the degradation ``recon_apodization``.
"""

from __future__ import annotations

import math
from functools import partial

import torch

from spectramr_io import _native, dispatch, gpu
from spectramr_io.low_field.fourier import centred_ft

__all__ = ["resample_inplane_kspace"]

_WINDOW = ("physics_registry", "recon_apodization")


def _ft2_cpu(x: torch.Tensor, *, inverse: bool) -> torch.Tensor:
    src = x.resolve_conj().contiguous().numpy()
    if inverse:
        return torch.from_numpy(_native.ifft2c(src))
    out = torch.empty(x.shape, dtype=x.dtype)
    _native.fft2c_into(src, out.numpy())
    return out


def _ft2(x: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """:func:`centred_ft` over the last two axes of complex64, by the native kernel on the CPU."""
    cuda = partial(centred_ft, ndim=2)
    return dispatch.by_backend(x, {"cpu": _ft2_cpu, "cuda": cuda})(x, inverse=inverse)


def _windowed_cpu(x: torch.Tensor, strength: float, options: dict[str, str]) -> torch.Tensor:
    out = torch.empty_like(x)
    _native.degrade_into(*_WINDOW, x.numpy(), out.numpy(), strength, 0, options=options)
    return out


def _windowed_cuda(x: torch.Tensor, strength: float, options: dict[str, str]) -> torch.Tensor:
    return gpu.degrade(*_WINDOW, x, strength, 0, options=options)


def _windowed(image: torch.Tensor, strength: float) -> torch.Tensor:
    """Complex ``[S, H, W]`` after a Hamming window of ``strength`` over its k-space."""
    x = image[:, None].contiguous()
    window = dispatch.by_backend(x, {"cpu": _windowed_cpu, "cuda": _windowed_cuda})
    return window(x, strength, {"window": "hamming"})[:, 0]


def _centre_ramp(n: int, m: int, device: torch.device) -> torch.Tensor:
    """Phase that moves an ``m``-sample grid onto the voxel centres of the same field of view.

    A cropped k-space keeps sample ``n // 2`` in place; voxel centres of a coarser grid sit
    elsewhere by a fraction of a voxel.
    """
    shift = (m // 2 + 0.5) / m - (n // 2 + 0.5) / n
    f = torch.arange(m, device=device, dtype=torch.float32) - m // 2
    return torch.polar(torch.ones_like(f), 2.0 * math.pi * shift * f)


def resample_inplane_kspace(
    volume: torch.Tensor,
    size: tuple[int, int],
    *,
    apodization: float,
    return_to_source_grid: bool,
) -> torch.Tensor:
    """Magnitude of ``[S, H, W]`` after keeping the central ``size`` block of its k-space.

    ``apodization`` in ``[0, 1]`` is the strength of the Hamming window over the kept block
    (0: a hard cut, which rings). With ``return_to_source_grid`` the block is zero-filled back to
    ``H x W``, otherwise the result is on the ``size`` grid of the same field of view.
    """
    if not 0.0 <= apodization <= 1.0:
        raise ValueError(f"apodization must be in [0, 1]; got {apodization}")
    rows, cols = volume.shape[-2:]
    if min(size) < 1 or size[0] > rows or size[1] > cols:
        raise ValueError(f"cannot keep a {tuple(size)} block of a {(rows, cols)} k-space.")
    top, left = rows // 2 - size[0] // 2, cols // 2 - size[1] // 2
    block = (..., slice(top, top + size[0]), slice(left, left + size[1]))
    k = _ft2(volume.to(torch.complex64))[block]
    if apodization > 0.0:
        k = _ft2(_windowed(_ft2(k, inverse=True), apodization))
    if return_to_source_grid:
        full = k.new_zeros(volume.shape)
        full[block] = k
        return _ft2(full, inverse=True).abs()
    ramp = _centre_ramp(rows, size[0], k.device)[:, None] * _centre_ramp(cols, size[1], k.device)
    # The orthonormal pair spreads the same energy over fewer samples.
    return _ft2(k * ramp, inverse=True).abs() * math.sqrt(size[0] * size[1] / (rows * cols))
