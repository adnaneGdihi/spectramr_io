"""Time ``reorient.canonical_tensor`` against torch ``flip + permute + contiguous`` on the same
device, per orientation class, interleaved in one process (median of warm reps).

    RAYON_NUM_THREADS=1 python profile/bench_reorient.py cpu
    python profile/bench_reorient.py cuda

Torch's thread count is set from ``RAYON_NUM_THREADS``, so both sides use the same threads.
"""

import os
import statistics
import sys
import time

import numpy as np
import torch
from spectramr_io import _native, reorient

CASES = {
    "flip x,y (inner contiguous)": ((0, 1, 2), (True, True, False)),
    "flip z (inner reversed)": ((0, 1, 2), (False, False, True)),
    "swap x,y (inner kept)": ((1, 0, 2), (False, False, False)),
    "inner axis moves (z->x)": ((2, 0, 1), (False, True, False)),
}
SHAPES = [(16, 256, 256, 64), (1, 256, 256, 64)]


def affine(w, flips):
    a = np.zeros((4, 4))
    for k in range(3):
        a[w[k], k] = -1.0 if flips[k] else 1.0
    a[3, 3] = 1.0
    return a


def torch_op(x, perm, fl):
    dims = [x.dim() - 3 + a for a in range(3) if fl[a]]
    lead = list(range(x.dim() - 3))
    return x.flip(dims).permute(*lead, *(x.dim() - 3 + p for p in perm)).contiguous()


def timed(fn, device, reps):
    out = []
    for _ in range(reps):
        if device == "cuda":
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            out.append(a.elapsed_time(b) / 1e3)
        else:
            t = time.perf_counter()
            fn()
            out.append(time.perf_counter() - t)
    return statistics.median(out)


def main(device):
    threads = int(os.environ.get("RAYON_NUM_THREADS", "1"))
    torch.set_num_threads(threads)
    print(f"BENCH device={device} threads={threads} torch={torch.__version__}")
    if device == "cuda":
        print("BENCH gpu", torch.cuda.get_device_name())
    for shape in SHAPES:
        x = torch.randn(shape, dtype=torch.complex64, device=device)
        gb = x.numel() * x.element_size() * 2 / 1e9  # one read, one write
        for name, (w, flips) in CASES.items():
            aff = affine(w, flips)
            perm, fl, _ = _native.reorient_plan(aff, shape[-3:])
            ours = lambda: reorient.canonical_tensor(x, aff)  # noqa: E731
            ref = lambda: torch_op(x, perm, fl)  # noqa: E731
            assert torch.equal(ours()[0], ref())
            reps = 15 if device == "cpu" and x.numel() > 1e7 else 40
            for _ in range(3):
                ours(), ref()
            to, tt = [], []
            for _ in range(3):  # interleaved rounds
                to.append(timed(ours, device, reps))
                tt.append(timed(ref, device, reps))
            to, tt = min(to), min(tt)
            print(
                f"BENCH {tuple(shape)} {name:<28} ours {to * 1e3:9.3f} ms {gb / to:7.1f} GB/s | "
                f"torch {tt * 1e3:9.3f} ms {gb / tt:7.1f} GB/s | x{tt / to:5.2f}"
            )


main(sys.argv[1])
