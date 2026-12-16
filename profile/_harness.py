"""Shared timing, environment stamping and result recording for the profile scenarios.

Every scenario compares the same operation across back ends (Python loop, numpy, torch on
CPU with MKL, torch on CUDA, Rust) so a claimed speed-up is a measured one. Numbers from a
laptop are relative only; absolute numbers come from the cluster (see scripts/profiling/).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import torch

# SPECTRAMR_PROFILE_RESULTS lets a cluster job keep each node family in its own directory.
RESULTS = Path(os.environ.get("SPECTRAMR_PROFILE_RESULTS") or Path(__file__).resolve().parent / "results")


def parse_args(description: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--device", default="auto", help="auto | cuda | cuda:N | cpu (cpu is opt-in)")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument(
        "--inprocess",
        action="store_true",
        help="skip worker/thread variants (Scalene profiles only the main process)",
    )
    return p.parse_args()


def pin_one_thread() -> None:
    """One torch thread and one Rayon thread, as the one-thread training processes run."""
    os.environ["RAYON_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def resolve_device(requested: str) -> torch.device:
    """Accelerator or raise; CPU only when the user dictates it (non-negotiable 9b)."""
    from spectramr.core.compute_device import resolve_torch_device

    return torch.device(resolve_torch_device(requested, pipeline="benchmark", source="cli").device)


def load_native():
    """The Rust extension, or None with the reason printed (absent is reported, never inferred)."""
    try:
        import spectramr_io
    except ImportError as exc:
        print(f"[native] not available ({exc}); run `make -C native develop`")
        return None
    return spectramr_io


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _lscpu() -> dict[str, str]:
    out = subprocess.run(["lscpu"], capture_output=True, text=True, check=False).stdout
    return {k.strip(): v.strip() for k, _, v in (ln.partition(":") for ln in out.splitlines())}


def env_stamp(device: torch.device) -> dict:
    cpu = _lscpu()
    flags = cpu.get("Flags", "").split()
    native = load_native()
    stamp = {
        "git": _git_sha(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "mkl": torch.backends.mkl.is_available(),
        "torch_threads": torch.get_num_threads(),
        "cpu": cpu.get("Model name"),
        "simd": [f for f in ("avx2", "avx512f", "avx512bw", "fma") if f in flags],
        "L1d": cpu.get("L1d cache"),
        "L2": cpu.get("L2 cache"),
        "L3": cpu.get("L3 cache"),
        "device": str(device),
        "native_features": native.cpu_features() if native else None,
        "native_mkl": native.mkl_provenance() if native else None,
    }
    if device.type == "cuda":
        stamp["gpu"] = torch.cuda.get_device_name(device)
        stamp["compute_capability"] = ".".join(map(str, torch.cuda.get_device_capability(device)))
    return stamp


@contextlib.contextmanager
def profile_region():
    """Turn Scalene on around the timed repetitions only (``make scalene-<name>`` sets the switch).

    Setup (fixtures, imports, coil-map precompute) would otherwise dominate the profile.
    """
    if os.environ.get("SPECTRAMR_SCALENE") != "1":
        yield
        return
    from scalene import scalene_profiler

    scalene_profiler.start()
    try:
        yield
    finally:
        scalene_profiler.stop()


def _time_cpu(fn: Callable[[], object], warmup: int, reps: int) -> list[float]:
    for _ in range(warmup):
        fn()
    samples = []
    with profile_region():
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            fn()
            samples.append((time.perf_counter_ns() - t0) / 1e6)
    return samples


def _time_cuda(fn: Callable[[], object], warmup: int, reps: int) -> list[float]:
    # Events + a final sync: without them only the kernel *launch* is timed.
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return samples


def device_room(device: torch.device) -> int:
    """Bytes torch can still allocate on ``device``: the driver's free memory plus what the
    caching allocator holds reserved but unused (it releases that before it raises)."""
    free, _ = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def summarize(samples: list[float], *, bytes_moved: int = 0, items: int = 0) -> dict:
    """Median/IQR/min in ms, plus GB/s (bytes_moved / median) and items/s when given."""
    q = statistics.quantiles(samples, n=4) if len(samples) >= 4 else [min(samples), 0, max(samples)]
    med = statistics.median(samples)
    row = {"median_ms": med, "iqr_ms": q[2] - q[0], "min_ms": min(samples), "reps": len(samples)}
    if bytes_moved:
        row["GBps"] = bytes_moved / (med / 1e3) / 1e9
    if items:
        row["items_per_s"] = items / (med / 1e3)
    return row


def bench(
    fn: Callable[[], object],
    *,
    on_cuda: bool,
    warmup: int,
    reps: int,
    bytes_moved: int = 0,
    items: int = 0,
) -> dict:
    samples = (_time_cuda if on_cuda else _time_cpu)(fn, warmup, reps)
    return summarize(samples, bytes_moved=bytes_moved, items=items)


class Recorder:
    """Prints a table as rows arrive and appends them to results/<scenario>.jsonl."""

    def __init__(self, scenario: str, device: torch.device) -> None:
        RESULTS.mkdir(exist_ok=True)
        self.path = RESULTS / f"{scenario}.jsonl"
        self.env = env_stamp(device)
        print(
            f"== {scenario} on {self.env['device']} | {self.env['cpu']} | simd {self.env['simd']}"
        )
        with self.path.open("a") as fh:
            fh.write(json.dumps({"env": self.env, "ts": time.time()}) + "\n")

    def add(self, variant: str, params: str, stats: dict) -> None:
        extra = "".join(f" {k}={stats[k]:.2f}" for k in ("GBps", "items_per_s") if k in stats)
        print(
            f"{variant:<28} {params:<22} {stats['median_ms']:9.3f} ms "
            f"(iqr {stats['iqr_ms']:.3f}, min {stats['min_ms']:.3f}){extra}"
        )
        with self.path.open("a") as fh:
            fh.write(json.dumps({"variant": variant, "params": params, **stats}) + "\n")

    def skip(self, variant: str, params: str, reason: str) -> None:
        """A row that was not measured, printed and recorded with the reason."""
        print(f"{variant:<28} {params:<22} skipped: {reason}")
        with self.path.open("a") as fh:
            fh.write(json.dumps({"variant": variant, "params": params, "skipped": reason}) + "\n")
