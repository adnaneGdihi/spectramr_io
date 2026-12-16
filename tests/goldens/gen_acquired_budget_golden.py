"""Write ``acquired_budget_golden.npz``: the owner's #2160 line budget with its random draws.

Run: ``PYTHONPATH=<owner src> python tests/goldens/gen_acquired_budget_golden.py``.

The owner is ``spectramr.models.diffusion.acquired_line_budget``. Every random input is drawn
here from a seeded torch generator and recorded with the owner's output, so the native result
must equal it bitwise given those draws: the nested cascades, each sample's acquired support, the
rungs, the dynamic-mask draws and the per-seed ``randperm`` shuffles.

Line cases ``L{i}_*``: ``cascade`` (uint8 ``(T, N)``), ``strict``, ``order`` / ``kept`` / ``core``
(``rank_lines``) and ``drop`` (the owner's first-drop map, the primary ranking key), ``acq`` ``(B, N)``, ``steps`` ``(B)``, ``counts`` ``(B, T)``
(``acquired_budget``), ``lines`` ``(B, N)`` (``budget_lines``), ``draws`` / ``shuffle`` /
``budget`` / ``dyn`` (``dynamic_lines``). Bin cases ``B{i}_*``: ``cascade`` ``(T, H, W)``,
``core``, ``strict``, ``order`` / ``kept`` / ``rcore`` / ``drop`` (``rank_bins``). Defect cases ``D{i}_*``:
``kept``, ``n_core``, ``num_lines``, ``min_acquired``, ``strict`` and the owner's ``msg``
(empty for None).
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import torch
from spectramr.models.diffusion import acquired_line_budget as owner

HERE = Path(__file__).parent


def _nested(g: torch.Generator, t: int, n: int, centre_core: int) -> torch.Tensor:
    """A nested ``(t, n)`` bool cascade: rung 0 is full, later rungs keep fewer random lines."""
    pri = torch.rand(n, generator=g)
    centre = n // 2
    pri[max(0, centre - centre_core) : centre + centre_core + 1] += 2.0
    counts = torch.sort(torch.randint(max(2 * centre_core + 2, 2), n, (t - 1,), generator=g), descending=True).values
    rows = [torch.ones(n, dtype=torch.bool)]
    rank = torch.argsort(pri, descending=True)
    for c in counts.tolist():
        keep = torch.zeros(n, dtype=torch.bool)
        keep[rank[:c]] = True
        rows.append(keep)
    return torch.stack(rows)


def _acquired(g: torch.Generator, b: int, n: int) -> torch.Tensor:
    """Per-sample supports: a centred run (the M4Raw shape) or random lines, never empty."""
    rows = []
    for _ in range(b):
        if torch.rand(1, generator=g).item() < 0.5:
            m = int(torch.randint(n // 2, n + 1, (1,), generator=g))
            row = torch.zeros(n, dtype=torch.bool)
            row[(n - m) // 2 : (n - m) // 2 + m] = True
        else:
            row = torch.rand(n, generator=g) < 0.4 + 0.6 * torch.rand(1, generator=g).item()
        row[n // 2] = True
        rows.append(row)
    return torch.stack(rows)


def _u8(x: torch.Tensor) -> np.ndarray:
    return x.to(torch.uint8).numpy()


def lines_case(out: dict, i: int, seed: int, t: int, n: int, strict: bool, b: int = 8) -> None:
    g = torch.Generator().manual_seed(seed)
    cascade = _nested(g, t, n, int(torch.randint(0, 4, (1,), generator=g)))
    acq = _acquired(g, b, n)
    steps = torch.randint(0, t, (b,), generator=g)
    rk = owner.rank_lines(cascade, strict=strict)
    counts = owner.acquired_budget(rk.kept, acq.sum(-1), n, strict=strict)
    lines = owner.budget_lines(rk, steps, acq)
    seeds = [int(s) for s in torch.randint(0, 2**31 - 1, (b,), generator=g)]
    draws = torch.rand(b, n, generator=g) < 0.5
    dyn = owner.dynamic_lines(draws, acq, rk.core, seeds, counts[:, -1])
    shuffle = torch.stack([torch.randperm(n, generator=torch.Generator().manual_seed(s)) for s in seeds])
    for k, v in {
        "cascade": _u8(cascade), "strict": np.array(strict), "order": rk.order.numpy(),
        "drop": owner._first_drop(cascade).numpy(),
        "kept": rk.kept.numpy(), "core": _u8(rk.core), "acq": _u8(acq), "steps": steps.numpy(),
        "counts": counts.numpy(), "lines": _u8(lines), "draws": _u8(draws),
        "shuffle": shuffle.numpy(), "budget": counts[:, -1].numpy(), "dyn": _u8(dyn),
    }.items():
        out[f"L{i}_{k}"] = v


def bins_case(out: dict, i: int, seed: int, t: int, h: int, w: int, with_core: bool) -> None:
    g = torch.Generator().manual_seed(seed)
    cascade = _nested(g, t, h * w, 1).reshape(t, h, w)
    core = (torch.rand(h * w, generator=g) < 0.05) if with_core else None
    rk = owner.rank_bins(cascade, strict=True, core=core)
    out[f"B{i}_cascade"] = _u8(cascade)
    out[f"B{i}_core"] = _u8(core) if core is not None else np.zeros(0, np.uint8)
    out[f"B{i}_drop"] = owner._first_drop(cascade.reshape(t, -1)).numpy()
    out[f"B{i}_order"], out[f"B{i}_kept"], out[f"B{i}_rcore"] = rk.order.numpy(), rk.kept.numpy(), _u8(rk.core)


def defect_case(out: dict, i: int, kept: list[int], n_core: int, num_lines: int, min_acq: int, strict: bool) -> None:
    msg = owner.core_budget_defect(n_core, torch.tensor(kept), num_lines, min_acq, strict=strict)
    for k, v in {
        "kept": np.array(kept, np.int64), "n_core": np.array(n_core), "num_lines": np.array(num_lines),
        "min_acquired": np.array(min_acq), "strict": np.array(strict), "msg": np.array(msg or ""),
    }.items():
        out[f"D{i}_{k}"] = v


def main() -> None:
    out: dict[str, np.ndarray] = {}
    grid = itertools.product([2, 5, 10], [32, 33, 64, 256], [True, False])
    for i, (t, n, strict) in enumerate(grid):
        lines_case(out, i, 1000 + i, t, n, strict)
    for i, (t, shape, core) in enumerate(itertools.product([3, 8], [(16, 12), (17, 20)], [False, True])):
        bins_case(out, i, 2000 + i, t, *shape, core)
    ladders = [[256, 128, 64], [256, 200, 100, 50], [256, 250, 249]]
    cases = itertools.product(ladders, [9, 21, 40], [195, 120, 30], [True, False])
    for i, (kept, n_core, min_acq, strict) in enumerate(cases):
        defect_case(out, i, kept, n_core, 256, min_acq, strict)
    np.savez_compressed(HERE / "acquired_budget_golden.npz", **out)
    print(f"wrote {len(out)} arrays")


if __name__ == "__main__":
    main()
