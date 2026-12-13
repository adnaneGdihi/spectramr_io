"""Time the prefix Pipe-Menon density compensation: the owner's `pipe_menon_prefix_dcf`, the
native CPU kernel at 1 and N threads, and the native CUDA kernel (median of warm reps).

    python profile/bench_nufft_dcf.py cpu
    python profile/bench_nufft_dcf.py cuda

The solvers differ (owner: sample-distance Kaiser-Bessel; native: the NUFFT grid, ruling
2026-12-09), so this compares the cost of producing one `[T, N]` ladder of weights.
"""

import importlib.util
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import spectramr_io as nat
import torch

SIZE, ARMS, PER, RUNGS, ITERS = 128, 64, 512, 8, 10


def med(fn, reps=3):
    fn()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return statistics.median(t)


def trajectory():
    k, _ = nat.masks.nufft_trajectory(
        "spiral",
        SIZE,
        SIZE,
        {"num_arms": ARMS, "num_turns": 16.0, "samples_per_arm": PER, "golden_angle": True},
    )
    m = k.shape[1]
    return np.ascontiguousarray(k), [
        max(1, round(m / (1 + 3 * r / (RUNGS - 1)))) for r in range(RUNGS)
    ]


def cpu() -> None:
    from spectramr.infrastructure.physics.gridding import IterativeDCF
    from spectramr.models.diffusion.noncartesian_spiral_process import pipe_menon_prefix_dcf

    k, lens = trajectory()
    grid = torch.from_numpy(k) * (SIZE / (2 * math.pi))
    n = k.shape[1]
    print(f"BENCH samples={n} rungs={RUNGS} iters={ITERS} image={SIZE}")
    owner = lambda: pipe_menon_prefix_dcf(grid, torch.tensor(lens), IterativeDCF())  # noqa: E731
    print(f"BENCH owner_prefix_dcf_s {med(owner, 1):.3f}")
    for t in (1, 8):
        s = med(lambda: nat.nufft2d_prefix_dcf(k, lens, SIZE, SIZE, ITERS, threads=t))
        print(f"BENCH native_cpu_prefix_dcf_s threads={t} {s:.3f}")


def cuda() -> None:
    def lib(pkg, stem):
        root = Path(next(iter(importlib.util.find_spec(pkg).submodule_search_locations)), "lib")
        return str(sorted(root.glob(f"{stem}.so.*"))[0])

    nat.nufft2d_cuda_init(lib("nvidia.cufft", "libcufft"), lib("nvidia.cuda_nvrtc", "libnvrtc"))
    dev = torch.device("cuda", torch.cuda.current_device())
    k, lens = trajectory()
    m = k.shape[1]
    tj = torch.from_numpy(k).to(dev)
    plan = torch.empty(
        nat.nufft2d_cuda_plan_layout(m, SIZE, SIZE)["bytes"], dtype=torch.uint8, device=dev
    )
    scratch = torch.empty(
        nat.nufft2d_cuda_dcf_scratch_bytes(SIZE, SIZE, m, RUNGS), dtype=torch.uint8, device=dev
    )
    out = torch.empty(RUNGS, m, device=dev)
    stream = torch.cuda.current_stream(dev).cuda_stream

    def run():
        nat.nufft2d_cuda_prefix_dcf(
            dev.index,
            stream,
            tj.data_ptr(),
            m,
            SIZE,
            SIZE,
            lens,
            ITERS,
            plan.data_ptr(),
            scratch.data_ptr(),
            out.data_ptr(),
        )
        torch.cuda.synchronize()

    gpu = torch.cuda.get_device_name(dev)
    print(f"BENCH samples={m} rungs={RUNGS} iters={ITERS} image={SIZE} gpu={gpu}")
    print(f"BENCH native_cuda_prefix_dcf_s {med(run):.4f}")
    host = med(lambda: nat.nufft2d_prefix_dcf(k, lens, SIZE, SIZE, ITERS, threads=8))
    print(f"BENCH native_cpu_prefix_dcf_s threads=8 {host:.3f}")


if __name__ == "__main__":
    {"cpu": cpu, "cuda": cuda}[sys.argv[1]]()
