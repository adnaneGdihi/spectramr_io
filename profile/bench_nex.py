"""Time the registered NEX average of one real M4Raw subject against its owner.

    RAYON_NUM_THREADS=1 python profile/bench_nex.py cpu
    python profile/bench_nex.py cuda

``cpu``: the owner (``_average_reps`` with ``group_shifts``, torch on 1 thread as ``main.py`` pins
it) against the host average at 1 thread and at ``--threads``, then the whole file
(``average_group``: read, average, write) for both. ``cuda``: the device average (CUDA events around
the whole call, which synchronises through its shift download) against the owner and the host average
at 1 thread on the same repetitions, then the whole file with ``device="cuda"``. Interleaved in one
process, median of warm reps; ``BENCH`` lines.
"""

import argparse
import os
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from spectramr.data import nex_averaging as owner
from spectramr.data.datasets import m4raw_dataset as owner_ds
from spectramr.data.datasets import m4raw_registration as owner_reg
from spectramr_io import nex

ROOT = Path(os.environ.get("M4RAW_ROOT", os.environ.get("SPECTRAMR_DATABASES", "/nonexistent/spectramr_databases") + "/m4raw"))
SUBJECT = os.environ.get("NEX_SUBJECT", "2022061203_T1")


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


def owner_average(ts):
    w = owner_reg.registration_window(ts[0].shape[0])
    shifts = owner_reg.group_shifts([t[w.start : w.stop] for t in ts])
    return owner_ds._average_reps(ts, "phase_aligned_mean", shifts=shifts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backend", choices=["cpu", "cuda"])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(1)
    paths = sorted((ROOT / "data" / "multicoil_val" / "multicoil_val").glob(f"{SUBJECT}[0-9][0-9].h5"))
    arrays = [nex.read_kspace(q) for q in paths]
    ts = [torch.from_numpy(x) for x in arrays]
    print(f"BENCH subject={SUBJECT} reps={len(paths)} shape={tuple(arrays[0].shape)} backend={a.backend}")
    out = {}
    out["owner_ms"] = med(lambda: owner_average(ts), a.reps)
    out["host_t1_ms"] = med(lambda: nex.average_reps(arrays, threads=1), a.reps)
    if a.backend == "cpu":
        out[f"host_t{a.threads}_ms"] = med(lambda: nex.average_reps(arrays, threads=a.threads), a.reps)
    else:
        dev = [t.cuda() for t in ts]
        torch.cuda.synchronize()
        out["cuda_ms"] = med(lambda: nex.average_reps(dev), a.reps, torch.cuda.synchronize)
        got, want = nex.average_reps(dev).kspace.cpu().numpy(), nex.average_reps(arrays).kspace
        out["rel_err_vs_host"] = float(np.abs(got - want).max() / np.abs(want).max())
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        dst = Path(tmp) / "o.h5"

        def theirs():
            dst.unlink(missing_ok=True)
            owner.average_group(paths, dst)

        def ours(device):
            def run():
                dst.unlink(missing_ok=True)
                nex.average_group(paths, dst, device=device)

            return run

        out["file_owner_ms"] = med(theirs, max(2, a.reps // 2))
        out["file_host_ms"] = med(ours("cpu"), max(2, a.reps // 2))
        if a.backend == "cuda":
            out["file_cuda_ms"] = med(ours("cuda"), max(2, a.reps // 2))
    for k, v in out.items():
        print(f"BENCH {k}={v:.3f}")


if __name__ == "__main__":
    main()
