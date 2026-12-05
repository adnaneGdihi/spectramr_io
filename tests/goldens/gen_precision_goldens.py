"""Write the goldens for the native precision plan and float16 pairs (``test_precision.py``).

Source tree: the integration branch at acf1e1b89f (``data/precision.py`` and
``data/collation/device_lift.py`` are not on ``feat/native-plane``). Run from that tree's root::

    PYTHONPATH=src python <plane>/native/tests/goldens/gen_precision_goldens.py

- ``precision_table.tsv``: every answer of ``PrecisionPlan(mode, compute)`` per torch dtype
  (``mode, compute, dtype, field, value``) plus its provenance (``dtype`` = ``-``).
- ``precision_casts.npz``: ``tensor.to(dtype)`` for every real -> float and complex -> complex pair,
  on values that separate the rounding paths (f16 halfway points, subnormals, overflow, NaN).
- ``precision_pairs.npz``: ``hold_as_pair`` and ``rebuild_from_pair`` on complex64/128.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.data.collation.device_lift import hold_as_pair, rebuild_from_pair
from spectramr.data.precision import PrecisionPlan

HERE = Path(__file__).parent
RNG = np.random.default_rng(20261204)
DTYPES = [torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.float16,
          torch.float32, torch.float64, torch.complex64, torch.complex128]  # fmt: skip
FIELDS = ("target", "compute_dtype", "float_dtype", "served", "complex_dtype", "coordinate_dtype")


def table() -> list[str]:
    rows = ["mode\tcompute\tdtype\tfield\tvalue"]
    for mode in ("single", "double", "half", "header"):
        for compute in (None, torch.float32, torch.float64):
            plan = PrecisionPlan(mode, compute)
            c = "-" if compute is None else str(compute).removeprefix("torch.")
            for k, v in plan.provenance().items():
                rows.append(f"{mode}\t{c}\t-\t{k}\t{v}")
            rows.append(f"{mode}\t{c}\t-\tcasts_down_at_entry\t{plan.casts_down_at_entry}")
            for d in DTYPES:
                for f in FIELDS:
                    rows.append(f"{mode}\t{c}\t{d}\t{f}\t{getattr(plan, f)(d)}")
                try:
                    af = str(plan.as_float(torch.zeros(1, dtype=d)).dtype)
                except TypeError:
                    af = "TypeError"
                rows.append(f"{mode}\t{c}\t{d}\tas_float\t{af}")
    return rows


def _hard_values() -> np.ndarray:
    halves = np.arange(0, 0x7C00, dtype=np.uint16).view(np.float16).astype(np.float64)
    mids = (halves[:-1] + halves[1:]) / 2  # f16 halfway points; a sample keeps the file small
    mids = np.concatenate(
        [
            RNG.choice(mids[:1024], 250, replace=False),
            RNG.choice(mids, 700, replace=False),
            mids[-50:],
        ]
    )
    near = np.concatenate([mids, np.nextafter(mids, 0), np.nextafter(mids, 1)])
    # just above a halfway point by less than f32 resolves: f32 rounds onto it, then ties to even
    above = mids * (1 + 2.0**-40)
    extra = [0.0, -0.0, 65504.0, 65519.99, 65520.0, 1e6, 1e-9, 2.0**-25, np.inf, -np.inf, np.nan]
    x = np.concatenate([near, -near[::7], above, -above[::5], extra])
    return RNG.permutation(x)


def casts() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    hard = _hard_values()
    ints = {
        "uint8": RNG.integers(0, 256, 1024).astype(np.uint8),
        "int16": RNG.integers(-(2**15), 2**15, 1024).astype(np.int16),
        "int32": np.concatenate([RNG.integers(-(2**31), 2**31, 1000), [65504, 65519, 65520, 2049]]),
    }
    ints["int32"] = ints["int32"].astype(np.int32)
    sources = {
        "float64": hard,
        "float32": hard.astype(np.float32),
        "float16": hard.astype(np.float16),
    }
    sources.update(ints)
    for name, x in sources.items():
        for dst in (torch.float16, torch.float32, torch.float64):
            out[f"{name}->{str(dst).removeprefix('torch.')}"] = torch.from_numpy(x).to(dst).numpy()
        out[f"src/{name}"] = x
    z128 = (hard[: hard.size // 2 * 2].reshape(-1, 2) @ np.array([1, 1j])).astype(np.complex128)
    out["src/complex128"] = z128
    out["src/complex64"] = z128.astype(np.complex64)
    for s in ("complex64", "complex128"):
        for d in (torch.complex64, torch.complex128):
            out[f"{s}->{str(d).removeprefix('torch.')}"] = (
                torch.from_numpy(out[f"src/{s}"]).to(d).numpy()
            )
    return out


def pairs() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for i, (shape, dt) in enumerate(
        [((2, 3, 4), np.complex64), ((1, 5, 2, 3), np.complex128), ((3, 7), np.complex64)]
    ):
        z = (RNG.standard_normal(shape) * 30 + 1j * RNG.standard_normal(shape) * 1e-3).astype(dt)
        z.flat[0] = complex(1 + 2**-11 + 2**-40, 70000.0)
        held = hold_as_pair(torch.from_numpy(z))
        out[f"{i}/z"], out[f"{i}/held"] = z, held.numpy()
        for c in (torch.float32, torch.float64):
            out[f"{i}/rebuilt_{str(c).removeprefix('torch.')}"] = rebuild_from_pair(held[None], c)[
                0
            ].numpy()
    return out


if __name__ == "__main__":
    (HERE / "precision_table.tsv").write_text("\n".join(table()) + "\n")
    np.savez_compressed(HERE / "precision_casts.npz", **casts())
    np.savez_compressed(HERE / "precision_pairs.npz", **pairs())
    for name in ("precision_table.tsv", "precision_casts.npz", "precision_pairs.npz"):
        size = (HERE / name).stat().st_size
        assert size < 500_000, f"{name} is {size} bytes"
        print(name, size)
