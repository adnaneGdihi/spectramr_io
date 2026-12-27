"""Gibbs ringing removal by local subvoxel shifts (Kellner et al., Magn. Reson. Med. 2016).

Ringing is the sinc response of a truncated k-space, sampled at its extrema or its zeros according
to where an edge falls between voxels. Each voxel is shifted by the fraction that puts it on the
zeros, where the image around it oscillates least, and interpolated back.
"""

from __future__ import annotations

import math
from typing import Any

from spectramr_io import dispatch

__all__ = ["UNRING", "unring", "unring_run"]

#: The op's row in ``coverage.TENSOR_OPS``.
UNRING = "cleanup:unring"


def _along_last(x: Any, shifts: int, window: tuple[int, int]) -> Any:
    """``x`` ``(..., N)`` with the ringing along the last axis removed."""
    import torch

    n = x.shape[-1]
    spectrum = torch.fft.fft(x)
    turn = 2j * math.pi * torch.fft.fftfreq(n, device=x.device, dtype=torch.float64)
    best = torch.full(x.shape, torch.inf, dtype=x.real.dtype, device=x.device)
    out = x.clone()
    # Smallest shift first, so that a tie (a flat region) keeps the voxel where it is.
    for k in sorted(range(-shifts, shifts + 1), key=lambda v: (abs(v), v)):
        s = k / (2 * shifts)
        moved = torch.fft.ifft(spectrum * (turn * s).exp().to(spectrum.dtype))
        if not x.is_complex():
            moved = moved.real
        jump = (moved - moved.roll(1, -1)).abs()  # jump[i] = |I(i) - I(i - 1)|
        ahead = sum(jump.roll(-i, -1) for i in range(window[0], window[1] + 1))
        behind = sum(jump.roll(i - 1, -1) for i in range(window[0], window[1] + 1))
        score = torch.minimum(ahead, behind)
        side = 1 if s >= 0 else -1
        back = moved + abs(s) * (moved.roll(side, -1) - moved)
        better = score < best
        best = torch.where(better, score, best)
        out = torch.where(better, back, out)
    return out


def unring_run(
    image: Any, *, axes: tuple[int, int], shifts: int, window: tuple[int, int],
    frame: tuple[int, int] | None = None,
) -> Any:  # fmt: skip
    """The entry of ``cleanup:unring`` on both backends: torch on the image's device."""
    import torch

    x = image.detach().movedim(axes, (-2, -1))
    real = not x.is_complex()
    double = x.dtype in (torch.float64, torch.complex128)
    x = (
        x.to(torch.float64 if double else torch.float32)
        if real
        else x.to(torch.complex128 if double else torch.complex64)
    )
    h, w = x.shape[-2:]
    ch = 1 + torch.cos(2 * math.pi * torch.fft.fftfreq(h, device=x.device, dtype=torch.float64))
    cw = 1 + torch.cos(2 * math.pi * torch.fft.fftfreq(w, device=x.device, dtype=torch.float64))
    ch, cw = ch[:, None].expand(h, w), cw[None].expand(h, w)
    both = ch + cw
    # The share of each frequency corrected along h; the two shares add to 1 (the corner is halved).
    share = torch.where(both > 1e-12, cw / both.clamp(min=1e-12), 0.5)
    spectrum = torch.fft.fft2(x)
    along_h = torch.fft.ifft2(spectrum * share.to(x.real.dtype))
    along_w = torch.fft.ifft2(spectrum * (1 - share).to(x.real.dtype))
    if real:
        along_h, along_w = along_h.real, along_w.real
    out = _along_last(along_h.transpose(-1, -2), shifts, window).transpose(-1, -2)
    out = out + _along_last(along_w, shifts, window)
    return out.movedim((-2, -1), axes).to(image.dtype)


def unring(
    image: Any, *, axes: tuple[int, int], shifts: int = 20, window: tuple[int, int] = (1, 3)
) -> Any:
    """Removes Gibbs ringing in the plane of ``axes`` from a real or complex image or stack.

    ``axes`` are the two in-plane axes of the acquisition: ``(0, 1)`` for an ``(X, Y, Z)`` volume
    of axial slices, ``(-2, -1)`` for ``(..., H, W)``. ``2 * shifts + 1`` subvoxel shifts are tried,
    each scored by the total variation over the voxels ``window[0]`` to ``window[1]`` away on one
    side.

    The method assumes k-space sampled symmetrically and in full up to where it was cut, one voxel
    per sample. It is not valid after partial Fourier (the ringing along that axis has another
    period) or after zero-filled interpolation to a finer grid.
    """
    if not (image.is_floating_point() or image.is_complex()) or image.ndim < 2:
        raise ValueError("image must be real floating-point or complex, at least 2-D")
    pair = tuple(a % image.ndim for a in axes if -image.ndim <= a < image.ndim)
    if len(axes) != 2 or len(set(pair)) != 2:
        raise ValueError(f"axes must be two different axes of a {image.ndim}-D image, got {axes}")
    low, high = window
    if shifts < 1 or not 1 <= low <= high:
        raise ValueError("shifts must be at least 1 and window 1 <= first <= last")
    if min(image.shape[a] for a in pair) <= 2 * high:
        raise ValueError(f"the in-plane axes need more than {2 * high} voxels")
    return dispatch.op(UNRING, image, axes=pair, shifts=int(shifts), window=(low, high))
