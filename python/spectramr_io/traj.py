"""NUFFT trajectories and their analytic densities on a device.

``trajectory`` returns ``(traj (2, N), dcf (N,))`` float32 tensors of the owners'
``get_trajectory(kind, (h, w), **params)`` (``radial``, ``golden_angle``, ``spiral``, ``epi``).
``cpu``: the host builder, a CPU tensor. ``cuda``: the device builder writes straight into torch's
buffers on the current stream, so nothing is built on the host or uploaded; its bytes are the
host's. A request the device cannot reproduce bitwise (an angle past 2^19 rad), a build without
``--features cuda`` and a device type with no backend raise; nothing falls back.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from spectramr_io import _native, gpu

__all__ = ["backend", "trajectory", "trajectory_len"]


def backend(device: torch.device | str) -> str:
    """The backend that serves ``device``: ``"cpu"`` or ``"cuda"``; anything else raises."""
    kind = torch.device(device).type
    if kind == "cuda":
        if not hasattr(_native, "traj_cuda_build"):
            raise NotImplementedError(
                "trajectories on CUDA need the device builder; rebuild spectramr_io with "
                "`--features cuda` (it never builds on the host and uploads)"
            )
        return kind
    if kind != "cpu":
        raise ValueError(f"no trajectory backend for device type {kind!r}; use cpu or cuda")
    return kind


def trajectory_len(
    kind: str, shape: tuple[int, int], params: Mapping[str, Any] | None = None
) -> int:
    """The samples ``N`` of ``trajectory(kind, shape, params)``."""
    return _native.nufft_trajectory_len(kind, int(shape[0]), int(shape[1]), _opts(params))


def _opts(params: Mapping[str, Any] | None) -> dict[str, Any] | None:
    return dict(params) if params else None


def trajectory(
    kind: str,
    shape: tuple[int, int],
    params: Mapping[str, Any] | None = None,
    *,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(traj (2, N), dcf (N,))`` on ``device``, the owners' trajectory and analytic density."""
    dev = torch.device(device)
    which = backend(dev)
    h, w = int(shape[0]), int(shape[1])
    opts = _opts(params)
    if which == "cpu":
        traj, dcf = _native.nufft_trajectory(kind, h, w, opts)
        return torch.from_numpy(traj), torch.from_numpy(dcf)
    gpu.init()
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    dev = torch.device("cuda", index)
    n = _native.nufft_trajectory_len(kind, h, w, opts)
    traj = torch.empty(2, n, dtype=torch.float32, device=dev)
    dcf = torch.empty(n, dtype=torch.float32, device=dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _native.traj_cuda_build(index, stream, kind, h, w, traj.data_ptr(), dcf.data_ptr(), opts)
    return traj, dcf
