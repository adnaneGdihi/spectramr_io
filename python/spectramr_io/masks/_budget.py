"""Timestep masks and the acquired-line budget: the tensor level of ``spectramr_io.masks``.

The host runs the native kernels; a CUDA tensor runs on ``_family`` (bitwise the host per
``(seed, index)``, no host copy). ``masks`` re-exports every public name.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from spectramr_io import dispatch
from spectramr_io.masks import _family, _ints, _require, backend, resolve


def schedule_factors(schedule: Mapping[str, Any], timesteps: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(R(t), sampled fraction)`` per timestep: the owners' ``get_acceleration_factor`` and
    ``_target_sampling_fraction``."""
    return _require("schedule_factors")(dict(schedule), _ints(timesteps, "timesteps"))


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
    where = device if device is not None else getattr(timesteps, "device", torch.device("cpu"))
    _refuse_threads_on_cuda(where, "timestep_masks", threads)
    dev = resolve(where, op="timestep")
    if dev.type == "cuda":
        return _family.timestep_masks(
            family, params, schedule, timesteps, seed=seed, indices=indices, shape=shape,
            device=dev, dtype=dtype, draws=draws,
        )  # fmt: skip
    steps = _ints(timesteps, "timesteps")
    idx = _ints(indices, "indices")
    h, w = int(shape[0]), int(shape[1])
    host = torch.zeros((steps.size, h, w), dtype=torch.uint8)
    _require("timestep_masks_into")(
        family, dict(params), dict(schedule), steps, idx, host.numpy(), seed, draws, threads
    )
    return host.view(steps.size, 1, h, w).to(dtype=dtype)


def _refuse_threads_on_cuda(where: Any, op: str, threads: int | None) -> None:
    if torch.device(where).type == "cuda":  # before resolve(), which initialises the GPU
        dispatch.refuse_host_threads(op, threads)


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
    _refuse_threads_on_cuda(device, "cascade", threads)
    dev = resolve(device, op="timestep")
    if dev.type == "cuda":
        return _family.cascade(
            family, params, schedule, seed=seed, shape=shape, index=index, device=dev,
            dtype=dtype, nested_tolerance=nested_tolerance,
        )  # fmt: skip
    h, w = int(shape[0]), int(shape[1])
    n = int(schedule["num_timesteps"])
    host = torch.zeros((n, h, w), dtype=torch.uint8)
    _require("cascade_into")(
        family, dict(params), dict(schedule), host.numpy(), seed, index, nested_tolerance, threads
    )
    return host.view(n, 1, h, w).to(dtype=dtype)


#: ``(order, kept, core)`` of a ranking, as ``rank_lines`` / ``rank_bins`` return it.
Ranking = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _arr(x: torch.Tensor | Iterable, dtype: type) -> np.ndarray:
    a = x.detach().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return np.ascontiguousarray(a, dtype=dtype)


def _ranking(order: np.ndarray, kept: np.ndarray, core: np.ndarray) -> Ranking:
    return torch.from_numpy(order), torch.from_numpy(kept), torch.from_numpy(core).bool()


def rank_lines(cascade_lines: torch.Tensor, *, strict: bool) -> Ranking:
    """``(order [N], kept [T], core [N])`` of a nested ``[T, N]`` bool cascade of kept lines."""
    if backend(cascade_lines, op="budget") == "cuda":
        return _family.rank_lines(cascade_lines)
    rank = _require("budget_rank_lines")
    return _ranking(*rank(_arr(cascade_lines, np.uint8), bool(strict)))


def rank_bins(
    cascade_planes: torch.Tensor, *, strict: bool, core: torch.Tensor | None = None
) -> Ranking:
    """``rank_lines`` over the ``H * W`` bins of a ``[T, H, W]`` cascade; ``core`` ranks first."""
    if backend(cascade_planes, *([] if core is None else [core]), op="budget") == "cuda":
        return _family.rank_bins(cascade_planes, core)
    c = None if core is None else _arr(core.reshape(-1), np.uint8)
    rank = _require("budget_rank_bins")
    return _ranking(*rank(_arr(cascade_planes, np.uint8), bool(strict), c))


def acquired_budget(
    kept: torch.Tensor, n_acquired: torch.Tensor, n: int, *, strict: bool
) -> torch.Tensor:
    """``[B, T]`` long: the lines each sample keeps per rung over its acquired set."""
    if backend(kept, n_acquired, op="budget") == "cuda":
        return _family.acquired_budget(kept, n_acquired, n, strict=strict)
    count = _require("budget_counts")
    flat = count(_arr(kept, np.int64), _arr(n_acquired, np.int64), int(n), bool(strict))
    return torch.from_numpy(flat).reshape(n_acquired.numel(), kept.numel())


def budget_lines(
    ranking: Ranking, timesteps: torch.Tensor, acquired: torch.Tensor, *, strict: bool
) -> torch.Tensor:
    """``[B, N]`` bool: each sample's kept lines at its rung, over acquired lines only."""
    if backend(*ranking, timesteps, acquired, op="budget") == "cuda":
        return _family.budget_lines(ranking, timesteps, acquired, strict=strict)
    order, kept, _ = ranking
    out = np.zeros(acquired.shape, np.uint8)
    _require("budget_lines_into")(
        _arr(order, np.int64), _arr(kept, np.int64), bool(strict),
        _arr(timesteps, np.int64), _arr(acquired, np.uint8), out,
    )  # fmt: skip
    return torch.from_numpy(out).bool()


def dynamic_lines(
    draws: torch.Tensor,
    acquired: torch.Tensor,
    core: torch.Tensor,
    shuffle: torch.Tensor,
    budget: torch.Tensor,
) -> torch.Tensor:
    """``[B, N]`` bool: dynamic-mask lines ranked core, own draw, then ``shuffle`` (the owner's
    per-seed ``randperm``, ``[B, N]``), kept up to ``budget`` ``[B]``."""
    if backend(draws, acquired, core, shuffle, budget, op="budget") == "cuda":
        return _family.dynamic_lines(draws, acquired, core, shuffle, budget)
    out = np.zeros(acquired.shape, np.uint8)
    _require("dynamic_lines_into")(
        _arr(draws, np.uint8), _arr(acquired, np.uint8), _arr(core, np.uint8),
        _arr(shuffle, np.int64), _arr(budget, np.int64), out,
    )  # fmt: skip
    return torch.from_numpy(out).bool()


def core_budget_defect(
    n_core: int, kept: torch.Tensor, num_lines: int, min_acquired: int, *, strict: bool
) -> str | None:
    """Why ``min_acquired`` acquired lines cannot hold the ladder ``kept``, or None."""
    if backend(kept, op="budget") == "cuda":
        raise NotImplementedError(
            "core_budget_defect returns a message string, a host value: pass `kept` on the CPU"
        )
    return _require("budget_core_defect")(
        int(n_core), _arr(kept.reshape(-1), np.int64), int(num_lines), int(min_acquired), bool(strict)
    )
