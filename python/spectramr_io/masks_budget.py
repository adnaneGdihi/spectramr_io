"""The acquired-line budget (#2160) as tensors: the native port of ``acquired_line_budget.py``.

``rank_lines`` / ``rank_bins`` fix one ranking per plane shape from a nested full-support cascade;
``acquired_budget`` counts what each sample keeps per rung over its own acquired set;
``budget_lines`` and ``dynamic_lines`` pick the lines. Given the owner's draws (the cascade, each
sample's support, the per-seed ``randperm`` shuffles) the result is bitwise the owner's. Equal
ranking keys break by index, where the owner's ``argsort`` leaves ties unspecified.

Backends. ``cpu`` and ``cuda``: a CUDA tensor runs on ``masks_device`` and is never copied to the
host; ``core_budget_defect`` alone raises on CUDA, since its result is a message string. A device
torch cannot use raises ``ValueError``.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

from spectramr_io import _native

__all__ = [
    "acquired_budget",
    "backend",
    "budget_lines",
    "core_budget_defect",
    "dynamic_lines",
    "rank_bins",
    "rank_lines",
]

#: ``(order, kept, core)`` of a ranking, as ``rank_lines`` / ``rank_bins`` return it.
Ranking = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def backend(*tensors: torch.Tensor) -> str:
    """``"cpu"`` or ``"cuda"`` for the tensors' one device; any other device raises."""
    kinds = {t.device.type for t in tensors} or {"cpu"}
    if len(kinds) > 1:
        raise ValueError(f"the budget inputs mix devices {sorted(kinds)}; move them to one first")
    kind = kinds.pop()
    if kind not in ("cpu", "cuda"):
        raise ValueError(f"no acquired-line budget backend for device type {kind!r}; use cpu or cuda")
    return kind


def _device():
    from spectramr_io import masks_device

    return masks_device


def _require() -> None:
    if not hasattr(_native, "budget_counts"):
        raise RuntimeError(
            "spectramr_io was built without the budget bindings; rebuild with `--features parity`"
        )


def _arr(x: torch.Tensor | Iterable, dtype: type) -> np.ndarray:
    a = x.detach().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return np.ascontiguousarray(a, dtype=dtype)


def _ranking(order: np.ndarray, kept: np.ndarray, core: np.ndarray) -> Ranking:
    return torch.from_numpy(order), torch.from_numpy(kept), torch.from_numpy(core).bool()


def rank_lines(cascade_lines: torch.Tensor, *, strict: bool) -> Ranking:
    """``(order [N], kept [T], core [N])`` of a nested ``[T, N]`` bool cascade of kept lines."""
    if backend(cascade_lines) == "cuda":
        return _device().rank_lines(cascade_lines)
    _require()
    return _ranking(*_native.budget_rank_lines(_arr(cascade_lines, np.uint8), bool(strict)))


def rank_bins(
    cascade_planes: torch.Tensor, *, strict: bool, core: torch.Tensor | None = None
) -> Ranking:
    """``rank_lines`` over the ``H * W`` bins of a ``[T, H, W]`` cascade; ``core`` ranks first."""
    if backend(cascade_planes, *([] if core is None else [core])) == "cuda":
        return _device().rank_bins(cascade_planes, core)
    _require()
    c = None if core is None else _arr(core.reshape(-1), np.uint8)
    return _ranking(*_native.budget_rank_bins(_arr(cascade_planes, np.uint8), bool(strict), c))


def acquired_budget(
    kept: torch.Tensor, n_acquired: torch.Tensor, n: int, *, strict: bool
) -> torch.Tensor:
    """``[B, T]`` long: the lines each sample keeps per rung over its acquired set."""
    if backend(kept, n_acquired) == "cuda":
        return _device().acquired_budget(kept, n_acquired, n, strict=strict)
    _require()
    flat = _native.budget_counts(_arr(kept, np.int64), _arr(n_acquired, np.int64), int(n), bool(strict))
    return torch.from_numpy(flat).reshape(n_acquired.numel(), kept.numel())


def budget_lines(
    ranking: Ranking, timesteps: torch.Tensor, acquired: torch.Tensor, *, strict: bool
) -> torch.Tensor:
    """``[B, N]`` bool: each sample's kept lines at its rung, over acquired lines only."""
    if backend(*ranking, timesteps, acquired) == "cuda":
        return _device().budget_lines(ranking, timesteps, acquired, strict=strict)
    _require()
    order, kept, _ = ranking
    out = np.zeros(acquired.shape, np.uint8)
    _native.budget_lines_into(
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
    if backend(draws, acquired, core, shuffle, budget) == "cuda":
        return _device().dynamic_lines(draws, acquired, core, shuffle, budget)
    _require()
    out = np.zeros(acquired.shape, np.uint8)
    _native.dynamic_lines_into(
        _arr(draws, np.uint8), _arr(acquired, np.uint8), _arr(core, np.uint8),
        _arr(shuffle, np.int64), _arr(budget, np.int64), out,
    )  # fmt: skip
    return torch.from_numpy(out).bool()


def core_budget_defect(
    n_core: int, kept: torch.Tensor, num_lines: int, min_acquired: int, *, strict: bool
) -> str | None:
    """Why ``min_acquired`` acquired lines cannot hold the ladder ``kept``, or None."""
    if backend(kept) == "cuda":
        raise NotImplementedError(
            "core_budget_defect returns a message string, a host value: pass `kept` on the CPU"
        )
    _require()
    return _native.budget_core_defect(
        int(n_core), _arr(kept.reshape(-1), np.int64), int(num_lines), int(min_acquired), bool(strict)
    )
