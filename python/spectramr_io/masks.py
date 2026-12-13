"""The masks API of spectramr_io: one module for every mask the native crate draws.

Array level (numpy, in place, ``*_into``): families ``mask_into`` / ``mask_batch_into``, line sets
``line_mask_into``, ``first_drop_into``, repetition pairs ``rep_*``, trajectories
``trajectory_bins`` / ``trajectory_mask_into`` / ``nufft_trajectory*``, SLE ``sle_*`` and Poisson
``poisson_*``. Any name of the native ``_masks`` namespace is served here; a build without the
``parity`` feature carries only Poisson and the NUFFT trajectories and raises for the rest.

Tensor level: ``timestep_masks`` / ``cascade`` / ``schedule_factors`` (the cold-diffusion masks of
``timestep.rs``) and the acquired-line budget (``rank_lines`` ... ``core_budget_defect``, the port
of ``acquired_line_budget.py``). Only mask generation lives here; the use of a mask inside
``q_sample`` (``x_start * mask``) stays torch, so nothing is differentiated through these calls.

``timestep_masks`` is item ``b`` = the family's mask at ``timesteps[b]`` for draw ``indices[b]``;
``cascade`` is the whole ``(T, 1, H, W)`` table of one draw (gather from it on the device with
``table.index_select(0, t)``). Given the owner's draws (``draws=``, the cascade, each sample's
support, the per-seed ``randperm`` shuffles) the result is bitwise the owner's; the native stream is
equal to the owners' torch draws in distribution only. Equal ranking keys break by index, where the
owner's ``argsort`` leaves ties unspecified.

Backends. ``backend`` is the one device check: ``cpu`` serves; a CUDA tensor of the timestep masks
and the budget runs on ``masks_device`` (bitwise the host per ``(seed, index)``, no host copy; a
datum the host raises on lands in ``gpu_status``); a CUDA tensor of any other op raises
``NotImplementedError`` naming the masks SSOT step that brings it (trajectories M7, SLE and Poisson
M8) before any work; any other device raises ``ValueError``. Nothing is copied to the host behind
the caller's back.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from spectramr_io import _native, masks_device

__all__ = [
    "acquired_budget",
    "backend",
    "budget_lines",
    "cascade",
    "core_budget_defect",
    "dynamic_lines",
    "rank_bins",
    "rank_lines",
    "schedule_factors",
    "timestep_masks",
]

# op -> (what a refusal calls it, why CUDA raises; None: CUDA is served by ``masks_device``).
_OPS: dict[str, tuple[str, str | None]] = {
    "timestep": ("timestep-mask", None),
    "budget": ("acquired-line budget", None),
    "trajectory": (
        "trajectory",
        "trajectories have no CUDA path yet: they arrive with masks SSOT M7; build on the cpu",
    ),
    "sle": (
        "SLE-trace",
        "SLE traces have no CUDA path yet: they arrive with masks SSOT M8; build on the cpu",
    ),
    "poisson": (
        "Poisson-mask",
        (
            "Poisson-disc masks have no CUDA path yet: they arrive with masks SSOT M8; "
            "build on the cpu"
        ),
    ),
}


def _masks() -> Any:
    try:
        return _native._masks
    except AttributeError:  # pragma: no cover - a build without the namespace
        raise RuntimeError("spectramr_io was built without the masks bindings") from None


def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    try:
        return getattr(_masks(), name)
    except AttributeError:
        raise AttributeError(
            f"spectramr_io.masks has no {name!r}; a build without `--features parity` carries "
            "only the Poisson and NUFFT trajectory bindings"
        ) from None


def __dir__() -> list[str]:
    return sorted(set(globals()) | {n for n in dir(_masks()) if not n.startswith("_")})


def _require(name: str) -> Any:
    fn = getattr(_masks(), name, None)
    if fn is None:
        raise RuntimeError(
            f"spectramr_io was built without the mask bindings ({name}); rebuild with "
            "`--features parity`"
        )
    return fn


def _kind(x: Any) -> str:
    return torch.device(getattr(x, "device", x)).type


def backend(*where: Any, op: str) -> str:
    """``"cpu"`` when every device in ``where`` (devices, names or tensors) is the CPU.

    ``"cuda"`` for ``timestep`` and ``budget``; a CUDA device of ``trajectory``, ``sle`` or
    ``poisson`` raises ``NotImplementedError`` naming its masks SSOT step; mixed or other devices
    raise ``ValueError``.
    """
    if op not in _OPS:
        raise ValueError(f"unknown mask op {op!r}; one of {sorted(_OPS)}")
    label, why = _OPS[op]
    kinds = {_kind(x) for x in where} or {"cpu"}
    if len(kinds) > 1:
        raise ValueError(f"the {label} inputs mix devices {sorted(kinds)}; move them to one first")
    kind = kinds.pop()
    if kind == "cuda" and why is not None:
        raise NotImplementedError(why)
    if kind not in ("cpu", "cuda"):
        raise ValueError(f"no {label} backend for device type {kind!r}; use cpu")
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
    dev = torch.device(
        device if device is not None else getattr(timesteps, "device", torch.device("cpu"))
    )
    if backend(dev, op="timestep") == "cuda":
        return masks_device.timestep_masks(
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
    if backend(device, op="timestep") == "cuda":
        return masks_device.cascade(
            family, params, schedule, seed=seed, shape=shape, index=index, device=device,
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
        return masks_device.rank_lines(cascade_lines)
    rank = _require("budget_rank_lines")
    return _ranking(*rank(_arr(cascade_lines, np.uint8), bool(strict)))


def rank_bins(
    cascade_planes: torch.Tensor, *, strict: bool, core: torch.Tensor | None = None
) -> Ranking:
    """``rank_lines`` over the ``H * W`` bins of a ``[T, H, W]`` cascade; ``core`` ranks first."""
    if backend(cascade_planes, *([] if core is None else [core]), op="budget") == "cuda":
        return masks_device.rank_bins(cascade_planes, core)
    c = None if core is None else _arr(core.reshape(-1), np.uint8)
    rank = _require("budget_rank_bins")
    return _ranking(*rank(_arr(cascade_planes, np.uint8), bool(strict), c))


def acquired_budget(
    kept: torch.Tensor, n_acquired: torch.Tensor, n: int, *, strict: bool
) -> torch.Tensor:
    """``[B, T]`` long: the lines each sample keeps per rung over its acquired set."""
    if backend(kept, n_acquired, op="budget") == "cuda":
        return masks_device.acquired_budget(kept, n_acquired, n, strict=strict)
    count = _require("budget_counts")
    flat = count(_arr(kept, np.int64), _arr(n_acquired, np.int64), int(n), bool(strict))
    return torch.from_numpy(flat).reshape(n_acquired.numel(), kept.numel())


def budget_lines(
    ranking: Ranking, timesteps: torch.Tensor, acquired: torch.Tensor, *, strict: bool
) -> torch.Tensor:
    """``[B, N]`` bool: each sample's kept lines at its rung, over acquired lines only."""
    if backend(*ranking, timesteps, acquired, op="budget") == "cuda":
        return masks_device.budget_lines(ranking, timesteps, acquired, strict=strict)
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
        return masks_device.dynamic_lines(draws, acquired, core, shuffle, budget)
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
