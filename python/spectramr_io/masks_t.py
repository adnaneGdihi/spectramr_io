"""Timestep-dependent cold-diffusion masks as tensors on a device.

Only mask generation lives here. The use of a mask inside ``q_sample`` (``x_start * mask``) stays
torch, so nothing is differentiated through these calls.

``timestep_masks`` is item ``b`` = the family's mask at ``timesteps[b]`` for draw ``indices[b]``
(``_generate_batch_masks_dynamic`` with its per-sample seeds as ``indices``; the fixed cascade is
one index at every timestep, as ``cascade`` builds). ``cascade`` is the whole ``(T, 1, H, W)``
table of one draw that ``KSpaceMaskGenerator`` memoises per ``(pattern, shape)``; gather from it
on the device with ``table.index_select(0, t)`` and no host copy of ``t``.

Backends. ``cpu``: the Rust kernels run on scoped threads and the result is a CPU tensor. ``cuda``:
``masks_device`` builds the masks on the device, bitwise the host's per ``(seed, index)``, with no
host copy; a device torch cannot use raises ``ValueError`` and nothing falls back. Draws are the
native ``(seed, index)`` stream (equal to the owners' torch draws in distribution); pass ``draws``
to replay the owner's draws bitwise (host only).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from spectramr_io import _native

__all__ = ["backend", "cascade", "schedule_factors", "timestep_masks"]


def _require() -> None:
    if not hasattr(_native, "timestep_masks_into"):
        raise RuntimeError(
            "spectramr_io was built without the timestep mask bindings; rebuild with "
            "`--features parity`"
        )


def backend(device: torch.device | str) -> str:
    """The backend that serves ``device``: ``"cpu"`` or ``"cuda"``; others raise."""
    kind = torch.device(device).type
    if kind not in ("cpu", "cuda"):
        raise ValueError(f"no timestep-mask backend for device type {kind!r}; use cpu or cuda")
    return kind


def _ints(x: Any, name: str) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().reshape(-1).to("cpu")
    a = np.ascontiguousarray(np.asarray(x).reshape(-1))
    if a.dtype.kind not in "iu":
        raise TypeError(f"{name} must be integers, got {a.dtype}")
    return a.astype(np.int64, copy=False)


def schedule_factors(schedule: Mapping[str, Any], timesteps: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(R(t), sampled fraction)`` per timestep: the owners' ``get_acceleration_factor`` and
    ``_target_sampling_fraction``."""
    _require()
    return _native.schedule_factors(dict(schedule), _ints(timesteps, "timesteps"))


def timestep_masks(
    family: str,
    params: Mapping[str, Any],
    schedule: Mapping[str, Any],
    timesteps: Any,
    *,
    seed: int,
    indices: Any,
    shape: tuple[int, int],
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    draws: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    threads: int | None = None,
) -> torch.Tensor:
    """``[B, 1, H, W]`` masks of ``family`` at ``timesteps[b]`` for draw ``indices[b]``.

    ``device`` defaults to the device of ``timesteps`` (CPU for a list or array).
    """
    dev = torch.device(
        device if device is not None else getattr(timesteps, "device", torch.device("cpu"))
    )
    if backend(dev) == "cuda":
        from spectramr_io import masks_device

        return masks_device.timestep_masks(
            family, params, schedule, timesteps, seed=seed, indices=indices, shape=shape,
            device=dev, dtype=dtype, draws=draws,
        )  # fmt: skip
    _require()
    steps = _ints(timesteps, "timesteps")
    idx = _ints(indices, "indices")
    h, w = int(shape[0]), int(shape[1])
    host = torch.zeros((steps.size, h, w), dtype=torch.uint8)
    _native.timestep_masks_into(
        family, dict(params), dict(schedule), steps, idx, host.numpy(), seed, draws, threads
    )
    return host.view(steps.size, 1, h, w).to(dtype=dtype)


def cascade(
    family: str,
    params: Mapping[str, Any],
    schedule: Mapping[str, Any],
    *,
    seed: int,
    shape: tuple[int, int],
    index: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    nested_tolerance: float | None = None,
    threads: int | None = None,
) -> torch.Tensor:
    """``[T, 1, H, W]``: draw ``index`` at every timestep of the schedule, built in one call.

    ``nested_tolerance`` in ``(0, 1]`` enforces ``M_{t+1} <= M_t`` (the owners' ``enforce_nested``)
    and raises when a rung keeps less than that share of its own draw.
    """
    if backend(torch.device(device)) == "cuda":
        from spectramr_io import masks_device

        return masks_device.cascade(
            family, params, schedule, seed=seed, shape=shape, index=index, device=device,
            dtype=dtype, nested_tolerance=nested_tolerance,
        )  # fmt: skip
    _require()
    h, w = int(shape[0]), int(shape[1])
    n = int(schedule["num_timesteps"])
    host = torch.zeros((n, h, w), dtype=torch.uint8)
    _native.cascade_into(
        family, dict(params), dict(schedule), host.numpy(), seed, index, nested_tolerance, threads
    )
    return host.view(n, 1, h, w).to(dtype=dtype)
