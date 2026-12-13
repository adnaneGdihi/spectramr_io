"""``masks.trajectory``: the NUFFT trajectory and density weights as tensors, built on the device
for a CUDA request."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from spectramr_io import dispatch
from spectramr_io.masks import _masks, backend

__all__ = ["trajectory"]


def trajectory(
    kind: str,
    shape: tuple[int, int],
    params: Mapping[str, Any] | None = None,
    *,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(traj (2, N), dcf (N,))`` float32 of ``get_trajectory(kind, shape, **params)`` on
    ``device``. On CUDA the device builder writes torch's buffers (no host build or upload, the
    host's bytes); a request past 2^19 rad of angle raises."""
    dev = torch.device(device)
    on = backend(dev, op="trajectory")
    h, w = int(shape[0]), int(shape[1])
    opts = dict(params) if params else None
    if on == "cpu":
        traj, dcf = _masks().nufft_trajectory(kind, h, w, opts)
        return torch.from_numpy(traj), torch.from_numpy(dcf)
    ordinal, stream = dispatch.frame(dev)
    dev = torch.device("cuda", ordinal)
    n = _masks().nufft_trajectory_len(kind, h, w, opts)
    traj = torch.empty(2, n, dtype=torch.float32, device=dev)
    dcf = torch.empty(n, dtype=torch.float32, device=dev)
    _masks().traj_cuda_build(ordinal, stream, kind, h, w, traj.data_ptr(), dcf.data_ptr(), opts)
    return traj, dcf
