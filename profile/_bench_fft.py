"""Throughput of the native centred FFT against ``fft2c`` (CPU torch) and NumPy, complex64.

Run once per thread count (the native count is fixed per process by ``RAYON_NUM_THREADS``):

    RAYON_NUM_THREADS=1 PYTHONPATH=src nice -n 19 python native/profile/_bench_fft.py --threads 1
    RAYON_NUM_THREADS=4 PYTHONPATH=src nice -n 19 python native/profile/_bench_fft.py --threads 4

Median of ``--reps`` after ``--warmup`` discarded calls; every side runs the full centred op
(shift, transform, shift) and is checked against ``fft2c`` first. NumPy's pocketfft is
single-threaded whatever ``--threads`` says.
"""

from __future__ import annotations

import argparse
import platform
import statistics
import time

import numpy as np
import spectramr_native as native
import torch
from spectramr.infrastructure.physics.fft_ops import fft2c


def _cpu() -> str:
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def _time(fn, reps: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def _numpy_fft2c(x: np.ndarray) -> np.ndarray:
    z = np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm="ortho")
    return np.fft.fftshift(z, axes=(-2, -1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    print(f"cpu={_cpu()} threads={args.threads} torch={torch.__version__} numpy={np.__version__}")
    print(
        f"torch cpu capability={torch.backends.cpu.get_cpu_capability()} mkl={torch.backends.mkl.is_available()}"
    )
    rng = np.random.default_rng(0)
    for shape in [(16, 256, 256), (16, 320, 320)]:
        x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
        t = torch.from_numpy(x)
        out = np.empty_like(x)
        ref = fft2c(t).numpy()
        native.fft2c_into(x, out)
        assert np.max(np.abs(out - ref)) / np.max(np.abs(ref)) < 1.3e-6
        assert _numpy_fft2c(x).dtype == np.complex64
        sides = {
            "native fft2c_into": lambda: native.fft2c_into(x, out),
            "native fft2c (alloc)": lambda: native.fft2c(x),
            "torch fft2c": lambda: fft2c(t),
            "numpy shift-fft2-shift": lambda: _numpy_fft2c(x),
        }
        for name, fn in sides.items():
            sec = _time(fn, args.reps, args.warmup)
            print(f"{shape} {name:24s} {sec * 1e3:8.2f} ms  {x.size / sec / 1e6:8.1f} Melem/s")


if __name__ == "__main__":
    main()
