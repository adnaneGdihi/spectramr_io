"""One planned digital-twin call on a device batch (``--features cuda`` wheel).

The device sibling of ``_native.degrade_twin_into``: ``x`` is the canonical complex64
``(slices, C, PE, RO)`` CUDA image, ``stages`` and ``levels`` the twin plan
(``digital_twin_plan.twin_plan``). With ``side_outputs=True`` it returns the twin's ``last_*``
fields as CUDA tensors (None for a stage that did not run), as the host call does. Marker embedding
(``degradation_only=False``) runs on the host only and is refused here by name. Enqueued on ``x``'s
device's current stream; nothing waits for it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from spectramr_io import _native, dispatch, gpu


def degrade_twin(
    x: Any,
    stages: Sequence[tuple[str, float]],
    levels: Mapping[str, Any],
    master_seed: int,
    *,
    out: Any | None = None,
    side_outputs: bool = False,
    markers: Mapping[str, Any] | None = None,
) -> Any:
    """``(out, side)`` when ``side_outputs`` else ``out``; ``out`` must not overlap ``x``."""
    import torch

    if markers is not None:
        raise NotImplementedError(
            "degrade_twin: marker embedding (degradation_only=False) has no CUDA path; run "
            "degrade_twin_into on the host"
        )
    gpu.init()
    dispatch.require_cuda(x, op="degrade_twin")
    if x.dtype != torch.complex64:
        raise ValueError("x must be a complex64 CUDA tensor")
    if x.dim() != 4 or not x.is_contiguous():
        raise ValueError(f"x must be a contiguous (slices, C, PE, RO) tensor, got {tuple(x.shape)}")
    if out is None:
        out = torch.empty_like(x)
    if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must have x's shape, dtype and device")
    dispatch.refuse_flagged(out, "degrade_twin")
    lo, hi = x.data_ptr(), x.data_ptr() + x.numel() * x.element_size()
    if out.data_ptr() < hi and lo < out.data_ptr() + out.numel() * out.element_size():
        raise ValueError("out overlaps x; the twin writes out while it reads x")
    shape = list(x.shape)
    dev = x.device.index
    ws = torch.empty(
        _native.gpu_degrade_twin_workspace(shape, dev), dtype=torch.uint8, device=x.device
    )
    b0 = pe = mask = None
    if side_outputs:
        s, _, h, w = shape
        b0 = torch.empty((s, h, w), dtype=torch.float32, device=x.device)
        pe = torch.empty_like(b0)
        mask = torch.empty(h, dtype=torch.float32, device=x.device)
    stream = dispatch.frame(x.device)[1]
    b0_fired, mask_fired = _native.gpu_degrade_twin(
        dev, stream, dispatch.resolved(x), out, shape, [(str(n), float(t)) for n, t in stages],
        dict(levels), int(master_seed), ws, b0_field=b0, pe_shift=pe, mask=mask,
    )  # fmt: skip
    if not side_outputs:
        return out
    side = {
        "last_b0_field": b0 if b0_fired else None,
        "last_pe_shift_field": pe if b0_fired else None,
        "last_undersampling_mask": mask.view(1, 1, -1, 1) if mask_fired else None,
        "last_elastic_displacement_px": None,
    }
    return out, side
