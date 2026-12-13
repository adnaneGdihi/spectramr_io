"""The masks API of spectramr_io: one module for every mask the native crate draws.

Array level (numpy, in place, ``*_into``): families ``mask_into`` / ``mask_batch_into``, line sets
``line_mask_into``, ``first_drop_into``, repetition pairs ``rep_*``, trajectories
``trajectory_bins`` / ``trajectory_mask_into`` / ``nufft_trajectory*``, SLE ``sle_*`` and Poisson
``poisson_*``. Any name of the native ``_masks`` namespace is served here; a build without the
``parity`` feature carries only Poisson and the NUFFT trajectories and raises for the rest.

Tensor level: ``trajectory`` (``(traj (2, N), dcf (N,))`` on a device), ``timestep_masks`` / ``cascade`` / ``schedule_factors`` (the cold-diffusion masks of
``timestep.rs``) and the acquired-line budget (``rank_lines`` ... ``core_budget_defect``, the port
of ``acquired_line_budget.py``). Only mask generation lives here; the use of a mask inside
``q_sample`` (``x_start * mask``) stays torch, so nothing is differentiated through these calls.

``timestep_masks`` is item ``b`` = the family's mask at ``timesteps[b]`` for draw ``indices[b]``;
``cascade`` is the whole ``(T, 1, H, W)`` table of one draw (gather from it on the device with
``table.index_select(0, t)``). Given the owner's draws (``draws=``, the cascade, each sample's
support, the per-seed ``randperm`` shuffles) the result is bitwise the owner's; the native stream is
equal to the owners' torch draws in distribution only. Equal ranking keys break by index, where the
owner's ``argsort`` leaves ties unspecified.

Backends. ``backend`` is the one device check: ``cpu`` serves; a CUDA tensor raises
``NotImplementedError`` naming the op and the masks SSOT step that brings it (timestep masks and
budget M6, SLE and Poisson M8) before any work; any other device raises ``ValueError``. A
trajectory on CUDA is built on the device (``--features cuda``). Nothing is copied to the host.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from spectramr_io import _native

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
    "trajectory",
]

# Ops with a CUDA path -> their native entry; without it the op's reason raises.
_DEVICE_ENTRY = {"trajectory": "traj_cuda_build"}
# op -> (what a refusal calls it, why CUDA raises): the CUDA raises of this module, by name.
_OPS: dict[str, tuple[str, str]] = {
    "timestep": (
        "timestep-mask",
        (
            "timestep masks have no CUDA path yet: device draws arrive with masks SSOT M5/M6; "
            "generate on cpu"
        ),
    ),
    "budget": (
        "acquired-line budget",
        (
            "the acquired-line budget has no CUDA path yet: the device budget arrives with masks "
            "SSOT M6; move the tensors to the CPU explicitly"
        ),
    ),
    "trajectory": (
        "trajectory",
        "trajectories on CUDA need the device builder: rebuild spectramr_io with `--features cuda`",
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
    """``"cpu"`` or ``"cuda"`` when every device in ``where`` (devices, names, tensors) is one.

    A CUDA device with no path for ``op`` raises ``NotImplementedError`` naming ``op`` (``timestep``, ``budget``,
    ``trajectory``, ``sle`` or ``poisson``) and its masks SSOT step; mixed or other devices raise
    ``ValueError``.
    """
    if op not in _OPS:
        raise ValueError(f"unknown mask op {op!r}; one of {sorted(_OPS)}")
    label, why = _OPS[op]
    kinds = {_kind(x) for x in where} or {"cpu"}
    if len(kinds) > 1:
        raise ValueError(f"the {label} inputs mix devices {sorted(kinds)}; move them to one first")
    kind = kinds.pop()
    if kind == "cuda":
        if not hasattr(_masks(), _DEVICE_ENTRY.get(op, "")):
            raise NotImplementedError(why)
        return kind
    if kind != "cpu":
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
    backend(dev, op="timestep")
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
    backend(device, op="timestep")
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
    backend(cascade_lines, op="budget")
    rank = _require("budget_rank_lines")
    return _ranking(*rank(_arr(cascade_lines, np.uint8), bool(strict)))


def rank_bins(
    cascade_planes: torch.Tensor, *, strict: bool, core: torch.Tensor | None = None
) -> Ranking:
    """``rank_lines`` over the ``H * W`` bins of a ``[T, H, W]`` cascade; ``core`` ranks first."""
    backend(cascade_planes, *([] if core is None else [core]), op="budget")
    c = None if core is None else _arr(core.reshape(-1), np.uint8)
    rank = _require("budget_rank_bins")
    return _ranking(*rank(_arr(cascade_planes, np.uint8), bool(strict), c))


def acquired_budget(
    kept: torch.Tensor, n_acquired: torch.Tensor, n: int, *, strict: bool
) -> torch.Tensor:
    """``[B, T]`` long: the lines each sample keeps per rung over its acquired set."""
    backend(kept, n_acquired, op="budget")
    count = _require("budget_counts")
    flat = count(_arr(kept, np.int64), _arr(n_acquired, np.int64), int(n), bool(strict))
    return torch.from_numpy(flat).reshape(n_acquired.numel(), kept.numel())


def budget_lines(
    ranking: Ranking, timesteps: torch.Tensor, acquired: torch.Tensor, *, strict: bool
) -> torch.Tensor:
    """``[B, N]`` bool: each sample's kept lines at its rung, over acquired lines only."""
    backend(*ranking, timesteps, acquired, op="budget")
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
    backend(draws, acquired, core, shuffle, budget, op="budget")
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
    backend(kept, op="budget")
    return _require("budget_core_defect")(
        int(n_core), _arr(kept.reshape(-1), np.int64), int(num_lines), int(min_acquired), bool(strict)
    )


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
    backend(dev, op="trajectory")
    h, w = int(shape[0]), int(shape[1])
    opts = dict(params) if params else None
    if dev.type == "cpu":
        traj, dcf = _masks().nufft_trajectory(kind, h, w, opts)
        return torch.from_numpy(traj), torch.from_numpy(dcf)
    from spectramr_io import gpu

    gpu.init()
    dev = torch.device("cuda", dev.index if dev.index is not None else torch.cuda.current_device())
    n = _masks().nufft_trajectory_len(kind, h, w, opts)
    traj = torch.empty(2, n, dtype=torch.float32, device=dev)
    dcf = torch.empty(n, dtype=torch.float32, device=dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _masks().traj_cuda_build(dev.index, stream, kind, h, w, traj.data_ptr(), dcf.data_ptr(), opts)
    return traj, dcf
