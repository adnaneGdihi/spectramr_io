"""Denoisers of the stepped solver tests, in torch on any device."""

import torch


def haar_details(x, inverse=False):
    """One level of the orthonormal 2-D Haar transform of ``(..., H, W)`` in place of its planes: the
    coarse band is the top-left quarter."""
    for dim in (-2, -1):
        if inverse:
            low, high = x.chunk(2, dim)
            pair = torch.stack([low + high, low - high], x.dim() + dim + 1 if dim == -2 else -1)
            x = pair.flatten(dim - 1, dim) if dim == -1 else pair.flatten(-3, -2)
        else:
            even, odd = (x.unflatten(dim, (-1, 2)).select(dim, i) for i in (0, 1))
            x = torch.cat([even + odd, even - odd], dim)
        x = x * 0.5**0.5
    return x


def soft_haar(x, t):
    """The prox of ``t ||D Psi x||_1``: a soft threshold of the Haar details, ``t`` per image."""
    c = haar_details(x)
    size = c.abs()
    kept = c * (1 - t[..., None, None] / size.clamp_min(1e-30)).clamp_min(0)
    h, w = (n // 2 for n in x.shape[-2:])
    kept[..., :h, :w] = c[..., :h, :w]
    return haar_details(kept, inverse=True).to(x.dtype)


def smooth(x):
    """A mean over each pixel and its four neighbours, periodic: linear and symmetric."""
    moved = (torch.roll(x, s, d) for s in (1, -1) for d in (-2, -1))
    return (x + sum(moved)) / 5


def drive(it, denoise):
    """The result of a stepped solve with ``denoise``."""
    while it.running:
        it.step(denoise(it.point))
    return it.result()
