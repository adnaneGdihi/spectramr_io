"""Time the power-iteration coil maps against their owner on real M4Raw k-space.

    RAYON_NUM_THREADS=1 python profile/bench_csm_power_iter.py cpu --threads 4
    python profile/bench_csm_power_iter.py cuda

The input is the central slices of one M4Raw scan, ACS-confined (``confine_to_acs(k, 24)``, the
``estimate_smaps_calibrated`` path), tiled to batches of ``B`` slices; kernel 6, 10 iterations.
``cpu``: the owner (torch on 1 thread, as ``main.py`` pins it) against the host maps at 1 thread
and at ``--threads``, two interleaved rounds. ``cuda``: CUDA events around the owner on the device
tensor and around the device maps (start cached, as in a loop), plus the host at 1 thread. Median
of warm reps; ``BENCH`` lines with ms per call and slices/s, and the parity of each result.
"""

import argparse
import os
import statistics
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from spectramr.infrastructure.physics.coil_sensitivity import confine_to_acs
from spectramr.infrastructure.physics.coil_sensitivity import estimate_csm_power_iter as owner
from spectramr_io import csm

M4RAW = Path(os.environ.get("M4RAW_DIR", os.environ.get("SPECTRAMR_DATABASES", "/nonexistent/spectramr_databases") + "/m4raw/data"))
FILE = "2022061203_T101.h5"


def batch(b):
    with h5py.File(M4RAW / "multicoil_val" / "multicoil_val" / FILE, "r") as f:
        d = f["kspace"].shape[0]
        k = torch.from_numpy(np.ascontiguousarray(f["kspace"][d // 2 - 2 : d // 2 + 2]))
    k = confine_to_acs(k, 24)
    return k.repeat((b + 3) // 4, 1, 1, 1)[:b].contiguous()


def wall(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def events(fn, reps):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def rel(got, want):
    g, w = got.detach().cpu(), want.detach().cpu()
    return float((g - w).abs().max() / w.abs().max())


def line(tag, row, b):
    cells = " ".join(f"{k}={v:.2f}ms({1e3 * b / v:.0f}/s)" for k, v in row.items())
    base = row.get("owner_ms") or row.get("owner_cuda_ms")
    speed = " ".join(f"{k}={base / v:.2f}x" for k, v in row.items() if not k.startswith("owner"))
    print(f"BENCH {tag} {cells} speedup_vs_owner {speed}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("backend", choices=["cpu", "cuda"])
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(1)
    dev = torch.cuda.get_device_name() if a.backend == "cuda" else "cpu"
    print(f"BENCH node={os.uname().nodename} device={dev} torch_threads={torch.get_num_threads()}")
    sizes = (1, 8) if a.backend == "cpu" else (1, 8, 32)
    for b in sizes:
        k = batch(b)
        tag = f"B={b} {'x'.join(map(str, k.shape[1:]))}"
        want = owner(k, k.shape[1], kernel_size=6)
        if a.backend == "cpu":
            for rnd in range(2):
                row = {"owner_ms": wall(lambda: owner(k, k.shape[1], kernel_size=6), a.reps)}
                for t in (1, a.threads):
                    row[f"rust_t{t}_ms"] = wall(
                        lambda: csm.estimate_csm_power_iter(k, k.shape[1], 6, threads=t), a.reps
                    )
                line(f"{tag} round={rnd}", row, b)
            got = csm.estimate_csm_power_iter(k, k.shape[1], 6)
            print(f"BENCH {tag} parity rel_vs_owner={rel(got, want):.2e}")
            continue
        kd = k.cuda()
        row = {
            "owner_cuda_ms": events(lambda: owner(kd, kd.shape[1], kernel_size=6), a.reps),
            "rust_cuda_ms": events(lambda: csm.estimate_csm_power_iter(kd, kd.shape[1], 6), a.reps),
        }
        if b <= 8:
            row["rust_host_t1_ms"] = wall(
                lambda: csm.estimate_csm_power_iter(k, k.shape[1], 6, threads=1), 3
            )
        line(tag, row, b)
        got = csm.estimate_csm_power_iter(kd, kd.shape[1], 6)
        print(f"BENCH {tag} parity rel_vs_owner_cpu={rel(got, want):.2e}")


if __name__ == "__main__":
    main()
