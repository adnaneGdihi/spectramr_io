"""Time the noise-covariance fit of one real M4Raw scan (the 2 central slices) against its owner.

    RAYON_NUM_THREADS=1 python profile/bench_noise_fit.py cpu
    python profile/bench_noise_fit.py cuda

``cpu``: the owner (``fit_scan_covariance``, torch on 1 thread as ``main.py`` pins it) against the
host fit at 1 thread and at ``--threads``. ``cuda``: the device fit (CUDA events around the whole
call, which synchronises through its two small downloads) against the owner on the same tensor
and the host fit at 1 thread. Interleaved in one process, median of warm reps; ``BENCH`` lines.
"""

import argparse
import os
import statistics
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from spectramr.infrastructure.physics.scan_coil_calibration import fit_scan_covariance as owner
from spectramr_io import noise_fit

M4RAW = Path(os.environ.get("M4RAW_DIR", os.environ.get("SPECTRAMR_DATABASES", "/nonexistent/spectramr_databases") + "/m4raw/data"))
FILES = ["2022061203_T101.h5", "2022061203_T201.h5", "2022061203_FLAIR01.h5"]


def scan(name):
    with h5py.File(M4RAW / "multicoil_val" / "multicoil_val" / name, "r") as f:
        d = f["kspace"].shape[0]
        lo = (d - 2) // 2
        return torch.from_numpy(np.ascontiguousarray(f["kspace"][lo : lo + 2]))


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backend", choices=["cpu", "cuda"])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(int(os.environ.get("RAYON_NUM_THREADS", "1")))
    dev = torch.cuda.get_device_name() if a.backend == "cuda" else "cpu"
    print(f"BENCH node={os.uname().nodename} device={dev} torch_threads={torch.get_num_threads()}")
    for name in FILES:
        k = scan(name)
        sup = noise_fit.pe_support(k)
        row = {"owner_ms": med(lambda: owner(k, sup), max(2, a.reps // 2))}
        if a.backend == "cpu":
            row["rust_t1_ms"] = med(lambda: noise_fit.fit_covariance(k, sup, threads=1), a.reps)
            row[f"rust_t{a.threads}_ms"] = med(
                lambda: noise_fit.fit_covariance(k, sup, threads=a.threads), a.reps
            )
        else:
            kd, sd = k.cuda(), sup.cuda()
            row["rust_t1_ms"] = med(lambda: noise_fit.fit_covariance(k, sup, threads=1), a.reps)
            try:
                row["owner_cuda_ms"] = med(lambda: owner(kd, sd), 2, torch.cuda.synchronize)
            except Exception as e:  # the owner's cuda eigh path may fail on a P100; say so
                row["owner_cuda_ms"] = float("nan")
                print(f"BENCH {name} owner on cuda failed: {type(e).__name__}: {str(e)[:120]}")
            row["rust_cuda_ms"] = med(lambda: noise_fit.fit_covariance(kd, sd), a.reps, torch.cuda.synchronize)
        print(f"BENCH {name} " + " ".join(f"{k_}={v:.1f}" for k_, v in row.items()))
        base = row["owner_ms"]
        print(f"BENCH {name} speedup_vs_owner " + " ".join(f"{k_}={base / v:.1f}x" for k_, v in row.items() if k_ != "owner_ms"))


if __name__ == "__main__":
    main()
