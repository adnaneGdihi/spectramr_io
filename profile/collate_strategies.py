"""Throughput and peak memory of the plane collates against the owners (``data/collation``).

Batch: 8 items of (16, 320, 320) complex64 (13.1 MB each, 105 MB per batch); ``ragged`` gives
every other item 312 columns so the image collate pads; ``slab_d5`` is (4, 320, 320, 5), so
the depth fold transposes. One niced process per (case, side,
threads): the parent runs each in a fresh child and reads its ``VmHWM`` after the timed calls,
minus a child that only built the items. Median of ``--reps`` after ``--warmup`` calls.

    PYTHONPATH=<wheel>:src nice -n 19 python native/profile/collate_strategies.py
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

CASES = ("image", "image_ragged", "robust", "slab", "slab_d5")
SHAPES = {"slab": (16, 320, 320, 1), "slab_d5": (4, 320, 320, 5)}


def _items(case: str):
    import torch

    g = torch.Generator().manual_seed(0)
    out = []
    for k in range(8):
        cols = 312 if case == "image_ragged" and k % 2 else 320
        shape = SHAPES.get(case, (16, 320, cols))
        z = torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g))
        key = "input" if case in SHAPES else "kspace"
        out.append({key: z, "id": f"s{k}", "slice": k})
    return out


def _collate(case: str, side: str, threads: int):
    if side == "owner":
        from spectramr.data.collation import strategies as s

        return {
            "image": s.ImageCollateStrategy().collate,
            "image_ragged": s.ImageCollateStrategy().collate,
            "robust": s.RobustCollateStrategy().collate,
            "slab": s.SlabCollateStrategy().collate,
            "slab_d5": s.SlabCollateStrategy().collate,
        }[case]
    from spectramr.data.plane import collation as p

    return {
        "image": p.ImageCollateStrategy(threads=threads).collate,
        "image_ragged": p.ImageCollateStrategy(threads=threads).collate,
        "robust": p.RobustCollateStrategy().collate,
        "slab": p.SlabCollateStrategy(threads=threads).collate,
        "slab_d5": p.SlabCollateStrategy(threads=threads).collate,
    }[case]


def _hwm() -> int:
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmHWM"):
                return int(line.split()[1])
    return 0


def child(case: str, side: str, threads: int, reps: int, warmup: int) -> None:
    import torch

    torch.set_num_threads(threads)
    items = _items(case)
    times = []
    if side != "base":
        fn = _collate(case, side, threads)
        for i in range(warmup + reps):
            t0 = time.perf_counter()
            batch = fn(items)
            dt = time.perf_counter() - t0
            del batch
            if i >= warmup:
                times.append(dt * 1e3)
    print(json.dumps({"ms": statistics.median(times) if times else 0.0, "hwm_kb": _hwm()}))


def _run(args, *extra) -> dict:
    cmd = [
        sys.executable,
        __file__,
        "--child",
        *map(str, extra),
        "--reps",
        str(args.reps),
        "--warmup",
        str(args.warmup),
    ]
    env = {**os.environ, "RAYON_NUM_THREADS": str(extra[2])}
    out = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env).stdout
    return json.loads(out.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", nargs=3, metavar=("CASE", "SIDE", "THREADS"))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    args = ap.parse_args()
    if args.child:
        case, side, t = args.child
        child(case, side, int(t), args.reps, args.warmup)
        return
    print("case,threads,side,median_ms,peak_mib_above_items")
    for case in args.cases:
        for t in args.threads:
            base = _run(args, case, "base", t)["hwm_kb"]
            for side in ("owner", "plane"):
                r = _run(args, case, side, t)
                print(
                    f"{case},{t},{side},{r['ms']:.2f},{(r['hwm_kb'] - base) / 1024:.1f}", flush=True
                )


if __name__ == "__main__":
    main()
