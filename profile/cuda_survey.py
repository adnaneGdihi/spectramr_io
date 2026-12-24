"""Time every production CUDA entry once, against the bandwidth of its card.

    python profile/cuda_survey.py --shapes 8,4,256 8,16,320 [--only csm mask] [--trace]
    python profile/cuda_survey.py --list            # no GPU

Per case and shape: CUDA-event time (warm, median and minimum), the host's enqueue time with the
device drained before and after, the same operation in torch where one expression does it, and the
time a device copy needs to move the bytes the call must read and write once. ``--trace`` adds one
profiled call: its launches and the kernels that take most of it. One JSON line per row.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter

import torch
from _cuda_survey_cases import CASES, TORCH, Ctx
from _harness import bench, resolve_device


def copy_gbps(device: torch.device) -> float:
    """Bytes read plus written per ns by a device copy of 256 MiB: the bound's bandwidth."""
    a = torch.zeros(1 << 28, dtype=torch.uint8, device=device)
    b = torch.empty_like(a)
    ms = bench(lambda: b.copy_(a), on_cuda=True, warmup=3, reps=20)["median_ms"]
    return 2 * a.numel() / ms / 1e6


def enqueue_ms(fn, reps: int) -> float:
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1e3)
    torch.cuda.synchronize()
    return statistics.median(out)


def trace(fn) -> tuple[int, str]:
    """Launches of one call and its slowest kernels (empty when CUPTI records nothing)."""
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    us, calls = Counter(), Counter()
    for e in p.events():
        if e.device_type.name == "CUDA":
            name = e.name.split("(")[0][:40]
            us[name] += e.device_time_total
            calls[name] += 1
    top = ", ".join(f"{k} {v / 1e3:.3f}ms x{calls[k]}" for k, v in us.most_common(6))
    return sum(calls.values()), top


def repetitions(fn, reps: int) -> int:
    """At most ``reps``, fewer when a call is slow, so a case costs about a second."""
    fn()
    ms = bench(fn, on_cuda=True, warmup=0, reps=1)["median_ms"]
    return max(5, min(reps, int(1000 / max(ms, 1e-3))))


def row(name: str, s: Ctx, gbps: float, args: argparse.Namespace) -> dict:
    fn, nbytes = CASES[name](s)
    reps = repetitions(fn, args.reps)
    st = bench(fn, on_cuda=True, warmup=2, reps=reps)
    out = {
        "case": name, "shape": f"{s.b}x{s.c}x{s.n}", "ms": st["median_ms"], "min": st["min_ms"],
        "iqr": st["iqr_ms"], "enqueue": enqueue_ms(fn, reps), "bound": nbytes / gbps / 1e6,
    }  # fmt: skip
    if name in TORCH:
        out["torch"] = bench(TORCH[name](s), on_cuda=True, warmup=2, reps=reps)["median_ms"]
    if args.trace:
        out["launches"], out["top"] = trace(fn)
    return out


def show(r: dict) -> str:
    t = f"{r['torch']:8.3f}" if "torch" in r else " " * 8
    head = f"{r['case']:<28} {r['shape']:<10} {r['ms']:9.3f} min {r['min']:9.3f} enq {r['enqueue']:7.3f}"
    tail = f"\n      {r['launches']} launches: {r['top']}" if "top" in r else ""
    return f"{head} bound {r['bound']:7.3f} x{r['ms'] / r['bound']:8.1f} torch {t}{tail}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--shapes", nargs="+", default=["8,4,256", "8,16,320"])
    p.add_argument("--only", nargs="*", default=[""], help="case name prefixes")
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--json", default=None, help="append the rows to this file")
    args = p.parse_args()
    names = [n for n in CASES if n.startswith(tuple(args.only))]
    if not names:
        raise SystemExit(f"no case starts with {args.only}")
    if args.list:
        print("\n".join(names))
        return
    import spectramr.core.native_extension  # noqa: F401  (the quantile rank rule the ops read)
    from spectramr_io import gpu

    device = resolve_device(args.device)
    gpu.init()
    gbps = copy_gbps(device)
    print(f"gpu {torch.cuda.get_device_name(device)}, copy {gbps:.0f} GB/s read + write")
    for shape in args.shapes:
        s = Ctx(*map(int, shape.split(",")), device)
        for name in names:
            try:
                r = row(name, s, gbps, args)
            except Exception as exc:  # a failed row is reported, the survey goes on
                print(
                    f"{name:<28} {shape:<10} FAILED {type(exc).__name__}: {str(exc)[:200]}",
                    flush=True,
                )
                torch.cuda.empty_cache()
                continue
            print(show(r), flush=True)
            if args.json:
                with open(args.json, "a") as fh:
                    fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
