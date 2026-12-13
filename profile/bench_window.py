"""Time sliding-window inference (extract -> predictor -> overlap-add) against its Python owner.

    python profile/bench_window.py cpu --threads 8
    python profile/bench_window.py cuda

The predictor is ``x * 1.0`` so the two halves around the model call are what is timed. ``cpu``:
the owner (torch on 1 thread, as ``main.py`` pins it) against ``window.sliding_window_inference``
at 1 thread and at ``--threads``, two interleaved rounds. ``cuda``: the owner and this library on
the same device tensor, ``torch.cuda.synchronize()`` around each call. Median of warm reps, one
discarded warm-up; every case also prints its parity against the owner (``gap`` relative to the
peak, and whether it is bitwise). ``BENCH`` lines.
"""

import argparse
import os
import statistics
import time

import torch
from spectramr.infrastructure.inference import sliding_window as owner
from spectramr_io import window

#: (name, input shape, roi, overlap, sw_batch_size): validation-sized volumes and slices.
CASES = [
    ("3d_64_r32_o50", (1, 1, 64, 64, 64), (32, 32, 32), 0.5, 4),
    ("3d_ragged_r48_o25", (2, 1, 96, 110, 90), (48, 48, 48), 0.25, 2),
    ("2d_320_r128_o25", (8, 1, 320, 320), (128, 128), 0.25, 1),
    ("2d_640x368_r96_o50", (4, 2, 368, 640), (96, 96), 0.5, 1),
]


def ident(x):
    return x * 1.0


def run(mod, x, roi, ov, per_call, **kw):
    if len(roi) == 3:
        return mod.sliding_window_inference(x, roi, ident, per_call, ov, **kw)
    return mod.sliding_window_inference_2d(x, roi, ident, ov, **kw)


def med(fn, reps, sync):
    fn()
    sync()
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def parity(a, b):
    gap = ((a - b).abs().max() / b.abs().max()).item()
    return f"gap={gap:.1e} bitwise={torch.equal(a, b)}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backend", choices=["cpu", "cuda"])
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(1)
    cuda = a.backend == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    name = torch.cuda.get_device_name() if cuda else "cpu"
    print(f"BENCH node={os.uname().nodename} device={name} torch_threads={torch.get_num_threads()}")
    for case, shape, roi, ov, per_call in CASES:
        g = torch.Generator().manual_seed(0)
        x = torch.randn(shape, generator=g)
        if cuda:
            x = x.cuda()
        want = run(owner, x, roi, ov, per_call)
        rec = {}
        got = run(window, x, roi, ov, per_call, record=rec)
        print(f"BENCH {case} windows={rec['windows']} backend={rec['backend']} {parity(got, want)}")
        rows = {}
        for _ in range(1 if cuda else 2):  # interleaved rounds on a shared node
            rows.setdefault("owner_ms", []).append(
                med(lambda: run(owner, x, roi, ov, per_call), a.reps, sync)
            )
            if cuda:
                rows.setdefault("rust_cuda_ms", []).append(
                    med(lambda: run(window, x, roi, ov, per_call), a.reps, sync)
                )
                continue
            for t in (1, a.threads):
                rows.setdefault(f"rust_t{t}_ms", []).append(
                    med(lambda t=t: run(window, x, roi, ov, per_call, threads=t), a.reps, sync)
                )
        best = {k: min(v) for k, v in rows.items()}
        print(f"BENCH {case} " + " ".join(f"{k}={v:.2f}" for k, v in best.items()))
        base = best["owner_ms"]
        speed = " ".join(f"{k}={base / v:.2f}x" for k, v in best.items() if k != "owner_ms")
        print(f"BENCH {case} speedup_vs_owner {speed}")


if __name__ == "__main__":
    main()
