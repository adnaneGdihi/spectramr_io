"""Time ``average_reps``' loader knobs (leave-one-out, supplied shifts, ``complex_mean``) against
``m4raw_dataset._average_reps`` (torch, 1 thread as ``main.py`` pins it) at 1 and N host threads,
on 3 repetitions of 8 slices x 8 coils x 256 x 256, and the file layer at 1 and N threads.

    python profile/bench_nex_knobs.py cpu --threads 8
    python profile/bench_nex_knobs.py cuda

Median of warm reps, interleaved in one process; ``BENCH`` lines (ms; the peak RSS of the process
in MiB for the file layer).
"""

import argparse
import os
import resource
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from spectramr.data import nex_averaging as owner_files
from spectramr.data.datasets import m4raw_dataset as owner_ds
from spectramr_io import nex

ROOT = Path(os.environ.get("M4RAW_ROOT", os.environ.get("SPECTRAMR_DATABASES", "/nonexistent/spectramr_databases") + "/m4raw"))
SUBJECT = os.environ.get("NEX_SUBJECT", "2022061203_T1")
SHAPE = (8, 8, 256, 256)
SHIFTS = [(0.0, 0.0), (1.5, -2.0), (-0.5, 1.0)]


def med(fn, reps, sync=None):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def reps_of(shape):
    g = np.random.default_rng(0)
    return [
        (g.standard_normal(shape) + 1j * g.standard_normal(shape)).astype(np.complex64)
        for _ in range(3)
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backend", choices=["cpu", "cuda"])
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(1)
    arrays = reps_of(SHAPE)
    ts = [torch.from_numpy(x) for x in arrays]
    print(f"BENCH shape={SHAPE} n=3 backend={a.backend}")
    cases = {
        "loo_phase_aligned_shifts": ("phase_aligned_mean", 0, SHIFTS),
        "loo_complex_mean": ("complex_mean", 0, None),
        "rep_pair_shifts": ("rep_pair", 0, SHIFTS),
        "all_phase_aligned": ("phase_aligned_mean", None, SHIFTS),
    }
    for name, (mode, ex, shifts) in cases.items():
        reg = None if shifts is not None else "none"
        kw = {"mode": mode, "exclude_index": ex, "shifts": shifts, "registration": reg}
        print(
            f"BENCH {name}_owner_ms={med(lambda: owner_ds._average_reps(ts, mode, ex, shifts), a.reps):.3f}"
        )
        if a.backend == "cpu":
            torch.set_num_threads(a.threads)
            ms = med(lambda: owner_ds._average_reps(ts, mode, ex, shifts), a.reps)
            torch.set_num_threads(1)
            print(f"BENCH {name}_owner_t{a.threads}_ms={ms:.3f}")
            for t in (1, a.threads):
                ms = med(lambda: nex.average_reps(arrays, threads=t, **kw), a.reps)
                print(f"BENCH {name}_host_t{t}_ms={ms:.3f}")
        else:
            dev = [t.cuda() for t in ts]
            torch.cuda.synchronize()
            ms = med(lambda: nex.average_reps(dev, **kw), a.reps, torch.cuda.synchronize)
            print(f"BENCH {name}_cuda_ms={ms:.3f}")
    paths = sorted(
        (ROOT / "data" / "multicoil_val" / "multicoil_val").glob(f"{SUBJECT}[0-9][0-9].h5")
    )
    device = "cuda" if a.backend == "cuda" else "cpu"
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        dst = Path(tmp) / "o.h5"

        def theirs():
            dst.unlink(missing_ok=True)
            owner_files.average_group(paths, dst)

        def ours(t):
            def run():
                dst.unlink(missing_ok=True)
                nex.average_group(paths, dst, device=device, threads=t)

            return run

        print(f"BENCH file_owner_ms={med(theirs, 3):.3f}")
        for t in (1, a.threads):
            print(f"BENCH file_group_t{t}_ms={med(ours(t), 3):.3f}")
    print(f"BENCH peak_rss_mib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}")


if __name__ == "__main__":
    main()
