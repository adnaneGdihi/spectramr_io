"""Time and peak memory of the power-iteration coil maps, on the CPU and on a CUDA device.

    python profile/bench_csm_power_iter.py cpu --threads 8
    python profile/bench_csm_power_iter.py cuda --shape 16 20 320 320

One shape per process, because the peak resident set of a process only grows. The input is complex
normal k-space, the cost does not depend on the values; ten iterations. ``cpu`` reports the wall
time and the growth of the peak resident set, output included; ``cuda`` the time between CUDA
events and the peak of torch's allocator above the input, which holds the maps and the workspace.
Median of warm calls.
"""

import argparse
import resource
import statistics
import time

import torch
from spectramr_io import csm


def cpu(k, kernel, reps, threads):
    def run():
        return csm.estimate_csm_power_iter(k, k.shape[1], kernel, threads=threads)

    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    run()
    grown = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        run()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times), grown


def cuda(k, kernel, reps, _):
    k = k.cuda()
    csm.estimate_csm_power_iter(k, k.shape[1], kernel)
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        csm.estimate_csm_power_iter(k, k.shape[1], kernel)
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times), (torch.cuda.max_memory_allocated() - held) / 2**20


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cpu", "cuda"])
    p.add_argument("--shape", type=int, nargs=4, default=[4, 4, 256, 256])
    p.add_argument("--kernel", type=int, default=7)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--reps", type=int, default=7)
    a = p.parse_args()
    k = torch.randn(*a.shape, dtype=torch.complex64, generator=torch.Generator().manual_seed(0))
    ms, mib = {"cpu": cpu, "cuda": cuda}[a.device](k, a.kernel, a.reps, a.threads)
    shape = "x".join(map(str, a.shape))
    print(f"BENCH {a.device} {shape} k{a.kernel} threads={a.threads} {ms:.2f} ms peak {mib:.0f} MiB")


if __name__ == "__main__":
    main()
