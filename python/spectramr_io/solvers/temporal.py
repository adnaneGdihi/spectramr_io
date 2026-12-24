"""The calibration data of an interleaved series (TGRAPPA): k-space averaged over its frames."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def temporal_calibration(
    kspace: torch.Tensor,
    mask: torch.Tensor,
    *,
    window: int | None = None,
    size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Every k-space sample averaged over the frames that measured it, for ``grappa``.

    ``kspace`` is ``(..., E, C, H, W)`` and ``mask`` ``(..., E, H, W)``, 0 or 1 and broadcastable to
    it. The result is ``(..., 1, C, h, w)``, one calibration for all frames. With ``window`` it is
    ``(..., E, C, h, w)``, each frame's from the ``window`` frames around it; at the ends of the
    series the window moves inwards. ``size`` keeps the central ``(h, w)`` samples, else all are
    kept. A sample that no frame of a window measured raises.

    Pass the result as ``solve("grappa", ..., arrays={"calibration": temporal_calibration(k, m)})``.
    """
    import torch

    if kspace.dim() < 4 or mask.dim() < 2:
        raise ValueError(
            f"kspace must be (..., E, C, H, W) and mask (..., E, H, W), got {tuple(kspace.shape)} "
            f"and {tuple(mask.shape)}"
        )
    frames, (h, w) = kspace.shape[-4], kspace.shape[-2:]
    if window is not None and not 1 <= window <= frames:
        raise ValueError(f"window must be in 1 to {frames} frames, got {window}")
    ch, cw = (h, w) if size is None else size
    if not (1 <= ch <= h and 1 <= cw <= w):
        raise ValueError(f"size must fit in {(h, w)}, got {(ch, cw)}")
    top, left = h // 2 - ch // 2, w // 2 - cw // 2
    m = mask.expand(*kspace.shape[:-3], h, w) != 0
    m = m[..., top : top + ch, left : left + cw]
    k = torch.where(m.unsqueeze(-3), kspace[..., top : top + ch, left : left + cw], 0)
    count = m.to(torch.float32)
    if window is None:
        k, count = k.sum(-4, keepdim=True), count.sum(-3, keepdim=True)
    else:
        first = (torch.arange(frames) - window // 2).clamp(0, frames - window).tolist()
        k = torch.stack([k[..., f : f + window, :, :, :].sum(-4) for f in first], -4)
        count = torch.stack([count[..., f : f + window, :, :].sum(-3) for f in first], -3)
    missing = int((count == 0).sum())
    if missing:
        raise ValueError(
            f"{missing} samples are measured by no frame of their window: the frames must interleave "
            "to a fully sampled plane; use a longer window or a smaller size"
        )
    return (k / count.unsqueeze(-3)).to(torch.complex64).contiguous()
