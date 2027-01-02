"""The centred orthonormal Fourier transform of torch tensors over their last axes, on either device."""

from __future__ import annotations

import torch

__all__ = ["centred_ft"]


def centred_ft(x: torch.Tensor, ndim: int, *, inverse: bool = False) -> torch.Tensor:
    """The transform of ``x`` over its last ``ndim`` axes, zero frequency and origin at ``n // 2``."""
    dims = tuple(range(x.ndim - ndim, x.ndim))
    transform = torch.fft.ifftn if inverse else torch.fft.fftn
    shape = x.shape[-ndim:]
    if any(n % 2 for n in shape):
        k = transform(torch.fft.ifftshift(x, dim=dims), dim=dims, norm="ortho")
        return torch.fft.fftshift(k, dim=dims)
    # On even axes both shifts are a factor of +-1 per sample, which is cheaper than moving the data.
    parity = torch.zeros(shape, dtype=torch.long, device=x.device)
    for axis, n in enumerate(shape):
        index = torch.arange(n, device=x.device)
        parity = parity + index.view(*(n if j == axis else 1 for j in range(ndim)))
    signs = (1 - 2 * (parity % 2)).to(x.real.dtype)
    return (signs * (-1) ** sum(n // 2 for n in shape)) * transform(
        x * signs, dim=dims, norm="ortho"
    )
