"""Masks on the device: the families, the cascade, the timestep masks and the acquired-line budget
on CUDA tensors, bitwise the host's per (seed, index) with no device-to-host copy.

The tensors' device picks this module (``masks`` routes a CUDA argument
here). Draws are made on the device from ``(seed, index)``; the host's draw-independent tables (a
density, the schedule's per-timestep fraction, a learned pattern) are built once by the host
owner and uploaded once per ``(family, schedule, shape, device)``. A datum the host raises on (a
timestep outside the schedule, a cascade whose nesting collapses) cannot raise without a sync: the
kernel records it and ``gpu_status.check()`` raises it, as for every device stage. Replaying the
owner's recorded ``draws`` is host-only and raises here.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from spectramr_io import _native, dispatch, gpu, gpu_status

__all__ = [
    "acquired_budget",
    "budget_lines",
    "cascade",
    "dynamic_lines",
    "message",
    "rank_bins",
    "rank_lines",
    "timestep_masks",
]

#: status code -> reason, per op name reserved with ``gpu_status``.
REASONS: dict[str, dict[int, str]] = {
    "masks:family": {
        1: "timestep {t:g} is outside the schedule [0, {n:g})",
        2: "the ranking holds fewer units than the plane needs after the core",
        3: "the ACS band lies outside the lines",
        4: (
            "enforce_nested collapsed the cascade below nested_tolerance={tol} of its own raw "
            "draw: nesting kept {kept:.4f} of k-space where the family's own draw kept {raw:.4f}"
        ),
        5: "draw index {t:g} exceeds 2^32",
    },
    "masks:budget": {
        1: "timestep {t:g} is out of range for {n:g} rungs",
        2: "the ranking is not a permutation of the lines",
    },
}


def message(name: str, code: int, who: str, aux: tuple[float, float], items: tuple) -> str:
    """The text of status ``code`` of op ``name`` for item ``who``."""
    opts = items[0] if items else {}
    text = REASONS[name][code].format(
        t=aux[0], n=aux[1], kept=aux[0], raw=aux[1], tol=opts.get("nested_tolerance")
    )
    return f"{name}: {who}: {text}"


def _ctx(x: torch.Tensor) -> tuple[tuple[int, int], torch.device]:
    gpu.init()
    dev = x.device
    return dispatch.frame(dev), dev


def _dev_ints(x: Any, dev: torch.device, name: str) -> torch.Tensor:
    """``x`` as contiguous int64 on ``dev``: a host sequence is uploaded, a tensor stays put."""
    if isinstance(x, torch.Tensor):
        if x.device != dev:
            raise ValueError(f"{name} is on {x.device}, the masks are on {dev}; move it explicitly")
        if x.dtype.is_floating_point or x.dtype == torch.bool:
            raise TypeError(f"{name} must be integers, got {x.dtype}")
        return x.reshape(-1).to(torch.int64).contiguous()
    a = np.ascontiguousarray(np.asarray(x).reshape(-1))
    if a.dtype.kind not in "iu":
        raise TypeError(f"{name} must be integers, got {a.dtype}")
    return torch.from_numpy(a.astype(np.int64, copy=False)).to(dev)


@lru_cache(maxsize=64)
def _plan(family: str, params: str, sched: str, h: int, w: int, dev: torch.device) -> dict:
    kind, rows, scalars, fraction, center, table, pattern = _native._masks.masks_device_plan(
        family, json.loads(params), json.loads(sched), h, w
    )
    up = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    return {
        "kind": kind,
        "rows": rows,
        "scalars": scalars,
        "nsteps": len(fraction),
        "tab": up(np.concatenate([fraction, center]).astype(np.float64)),
        "table": up(table) if len(table) else None,
        "pattern": None if pattern is None else (pattern[0], pattern[1], up(pattern[2])),
    }


def _reserve(name: str, dev: torch.device, items: tuple = ()) -> tuple:
    return gpu_status.reserve(name, (), dev, items)


def _run_family(
    family: str, params: Mapping, schedule: Mapping, steps: torch.Tensor, idx: torch.Tensor,
    seed: int, shape: tuple[int, int], dev: torch.device, record: tuple | None, out: torch.Tensor,
    status: torch.Tensor, aux: torch.Tensor,
) -> None:  # fmt: skip
    h, w = int(shape[0]), int(shape[1])
    p = _plan(family, json.dumps(dict(params), sort_keys=True), json.dumps(dict(schedule), sort_keys=True), h, w, dev)
    n = steps.numel()
    if idx.numel() != n:
        raise ValueError(f"{n} timesteps but {idx.numel()} draw indices")
    (d, s), _ = _ctx(steps)
    scratch = torch.zeros(_native._masks.gpu_masks_scratch("family", h, w, n), dtype=torch.uint8, device=dev)
    _native._masks.gpu_masks_family(
        (d, s), (p["kind"], p["rows"], h, w), (n, p["nsteps"], seed), p["scalars"],
        (steps, idx, p["tab"]), (p["table"], p["pattern"]), (out, status, aux, scratch), record,
    )  # fmt: skip


def timestep_masks(
    family: str, params: Mapping, schedule: Mapping, timesteps: Any, *, seed: int, indices: Any,
    shape: tuple[int, int], device: torch.device | str, dtype: torch.dtype = torch.float32,
    draws: Any = None,
) -> torch.Tensor:  # fmt: skip
    """``[B, 1, H, W]`` masks of ``family`` at ``timesteps[b]`` for draw ``indices[b]``, on CUDA."""
    if draws is not None:
        raise NotImplementedError(
            "replaying the owner's recorded draws is host-only; the device draws from (seed, index)"
        )
    dev = dispatch.device_of(device=device, op="masks.timestep_masks")
    steps, idx = _dev_ints(timesteps, dev, "timesteps"), _dev_ints(indices, dev, "indices")
    n = steps.numel()
    out = torch.empty((n, *map(int, shape)), dtype=torch.uint8, device=dev)
    status = torch.zeros(n, dtype=torch.int32, device=dev)
    aux = torch.zeros(2 * n, dtype=torch.float64, device=dev)
    _run_family(family, params, schedule, steps, idx, seed, shape, dev, _reserve("masks:family", dev), out, status, aux)  # fmt: skip
    gpu_status.landed(dev)
    return out.view(n, 1, *map(int, shape)).to(dtype)


def cascade(
    family: str, params: Mapping, schedule: Mapping, *, seed: int, shape: tuple[int, int],
    index: int = 0, device: torch.device | str, dtype: torch.dtype = torch.float32,
    nested_tolerance: float | None = None,
) -> torch.Tensor:  # fmt: skip
    """``[T, 1, H, W]``: draw ``index`` at every timestep of the schedule, built on the device."""
    dev = dispatch.device_of(device=device, op="masks.cascade")
    n = int(schedule["num_timesteps"])
    h, w = int(shape[0]), int(shape[1])
    steps = torch.arange(n, dtype=torch.int64, device=dev)
    idx = torch.full((n,), int(index), dtype=torch.int64, device=dev)
    out = torch.empty((n, h, w), dtype=torch.uint8, device=dev)
    status = torch.zeros(n, dtype=torch.int32, device=dev)
    aux = torch.zeros(2 * n, dtype=torch.float64, device=dev)
    items = ({"nested_tolerance": nested_tolerance},)
    if nested_tolerance is not None and not (0.0 < nested_tolerance <= 1.0):
        raise ValueError(f"nested_tolerance must lie in (0, 1], got {nested_tolerance}")
    record = _reserve("masks:family", dev, items)
    # The nesting folds the one status of both launches, so the family call folds nothing.
    _run_family(family, params, schedule, steps, idx, seed, shape, dev, record if nested_tolerance is None else None, out, status, aux)  # fmt: skip
    if nested_tolerance is not None:
        (d, s), _ = _ctx(steps)
        counts = torch.empty(_native._masks.gpu_masks_scratch("nest", h, w, n), dtype=torch.uint8, device=dev).view(torch.uint32)  # fmt: skip  # tn_count writes every slot
        _native._masks.gpu_masks_nest((d, s), (n, h * w), float(nested_tolerance), (out, counts, status, aux), record)  # fmt: skip
    gpu_status.landed(dev)
    return out.view(n, 1, h, w).to(dtype)


def _u8(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.uint8).contiguous()


def _scratch(op: str, h: int, w: int, b: int, dev: torch.device) -> torch.Tensor:
    return torch.zeros(_native._masks.gpu_masks_scratch(op, h, w, b), dtype=torch.uint8, device=dev)


def rank_lines(cascade_lines: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(order [N], kept [T], core [N])`` of a nested ``[T, N]`` cascade, on its device."""
    (d, s), dev = _ctx(cascade_lines)
    t, n = cascade_lines.shape
    order = torch.empty(n, dtype=torch.int64, device=dev)
    kept = torch.empty(t, dtype=torch.int64, device=dev)
    core = torch.empty(n, dtype=torch.uint8, device=dev)
    _native._masks.gpu_masks_budget_rank((d, s), (t, n, 1, False), (_u8(cascade_lines), None), (order, kept, core, _scratch("rank", n, 1, 1, dev)))  # fmt: skip
    return order, kept, core.bool()


def rank_bins(cascade_planes: torch.Tensor, core: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """``rank_lines`` over the ``H * W`` bins of a ``[T, H, W]`` cascade; ``core`` ranks first."""
    (d, s), dev = _ctx(cascade_planes)
    t, h, w = cascade_planes.shape
    order = torch.empty(h * w, dtype=torch.int64, device=dev)
    kept = torch.empty(t, dtype=torch.int64, device=dev)
    core_out = torch.empty(h * w, dtype=torch.uint8, device=dev)
    c = None if core is None else _u8(core.reshape(-1))
    _native._masks.gpu_masks_budget_rank((d, s), (t, h, w, True), (_u8(cascade_planes), c), (order, kept, core_out, _scratch("rank", h, w, 1, dev)))  # fmt: skip
    return order, kept, core_out.bool()


def acquired_budget(kept: torch.Tensor, n_acquired: torch.Tensor, n: int, *, strict: bool) -> torch.Tensor:  # fmt: skip
    """``[B, T]`` long: the lines each sample keeps per rung over its acquired set."""
    if n == 0:
        raise ValueError("a budget over zero lines")
    (d, s), dev = _ctx(kept)
    b, t = n_acquired.numel(), kept.numel()
    table = torch.empty((b, t), dtype=torch.int64, device=dev)
    _native._masks.gpu_masks_budget_counts((d, s), (n, t, b), bool(strict), (kept.to(torch.int64).contiguous(), n_acquired.to(torch.int64).contiguous(), table))  # fmt: skip
    return table


def budget_lines(ranking: tuple, timesteps: torch.Tensor, acquired: torch.Tensor, *, strict: bool) -> torch.Tensor:  # fmt: skip
    """``[B, N]`` bool: each sample's kept lines at its rung, over acquired lines only."""
    order, kept, _ = ranking
    (d, s), dev = _ctx(order)
    b, n = acquired.shape
    t = kept.numel()
    out = torch.empty((b, n), dtype=torch.uint8, device=dev)
    status = torch.zeros(b, dtype=torch.int32, device=dev)
    aux = torch.zeros(2 * b, dtype=torch.float64, device=dev)
    table = torch.empty((b, t), dtype=torch.int64, device=dev)
    nacq = torch.empty(b, dtype=torch.int64, device=dev)
    _native._masks.gpu_masks_budget_take(
        (d, s), (n, t, b), bool(strict),
        (order.to(torch.int64).contiguous(), kept.to(torch.int64).contiguous(), timesteps.to(torch.int64).contiguous(), _u8(acquired)),
        (table, nacq, out, status, aux, _scratch("take", n, 1, b, dev)), _reserve("masks:budget", dev),
    )  # fmt: skip
    gpu_status.landed(dev)
    return out.bool()


def dynamic_lines(draws: torch.Tensor, acquired: torch.Tensor, core: torch.Tensor, shuffle: torch.Tensor, budget: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """``[B, N]`` bool: dynamic-mask lines ranked core, own draw, then ``shuffle``."""
    (d, s), dev = _ctx(draws)
    b, n = draws.shape
    out = torch.empty((b, n), dtype=torch.uint8, device=dev)
    _native._masks.gpu_masks_budget_dynamic(
        (d, s), (n, b),
        (_u8(draws), _u8(acquired), _u8(core), shuffle.to(torch.int64).contiguous(), budget.to(torch.int64).contiguous()),
        (out, _scratch("dynamic", n, 1, b, dev)),
    )  # fmt: skip
    return out.bool()
