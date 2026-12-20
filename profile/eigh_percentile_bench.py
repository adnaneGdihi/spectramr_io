"""Timings of ``spectramr_io.eigh`` and ``spectramr_io.percentile`` against what callers run today.

eigh, per shape and dtype: the native CUDA kernel; ``torch.linalg.eigh`` on the device (cuSOLVER;
"failed" when it raises, as it does for large complex batches on some devices); the CPU round trip
``torch.linalg.eigh(a.cpu())`` moved back (gan_mri's ``_robust_eigh`` fallback); the native CPU
entry. Each column states its parity against the CUDA kernel (max relative eigenvalue error).
percentile: the CUDA entry against the numpy round trip of ``RescaleIntensity`` (``.cpu().numpy()``,
``np.percentile``, back to the device) and the native CPU entry on the same host copy.

Median of ``--reps`` after ``--warmup`` discarded calls, ``torch.cuda.synchronize()`` around each.
Prints a markdown report; ``python profile/eigh_percentile_bench.py [--reps 20]``.
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
import spectramr_io
import torch

EIGH_SHAPES = [(65536, 4), (65536, 8), (65536, 16), (16384, 32), (4096, 32)]
PCT_SHAPES = [(64, 256, 256), (256, 256, 256), (260, 256, 256)]
PS = (0.5, 99.5)


def timed(fn, reps, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(out)


def gram(b, n, dtype):
    g = torch.Generator().manual_seed(b + n)
    x = torch.complex(torch.randn(b, n, 2 * n, generator=g), torch.randn(b, n, 2 * n, generator=g))
    return (x @ x.mH / (2 * n)).to(dtype)


def rel(w, w0):
    w, w0 = w.double().cpu(), w0.double().cpu()
    return ((w - w0).abs() / w0.abs().amax(-1, keepdim=True)).max().item()


def bench_eigh(reps, warmup):
    print("| shape | dtype | native CUDA ms | torch.linalg.eigh CUDA ms | CPU round trip ms | "
          "native CPU ms | max rel eig err torch-cuda / roundtrip |")  # fmt: skip
    print("|---|---|---|---|---|---|---|")
    for b, n in EIGH_SHAPES:
        for dtype in (torch.complex64, torch.complex128):
            a = gram(b, n, dtype).cuda()
            w, _ = spectramr_io.eigh(a)
            native = timed(lambda: spectramr_io.eigh(a), reps, warmup)
            try:
                w_t = torch.linalg.eigh(a).eigenvalues
                dev = f"{timed(lambda: torch.linalg.eigh(a), reps, warmup):.3f}"
                e_t = f"{rel(w, w_t):.1e}"
            except (torch.linalg.LinAlgError, torch.cuda.OutOfMemoryError, RuntimeError) as e:
                dev, e_t = f"failed ({type(e).__name__})", "-"
                torch.cuda.empty_cache()

            def roundtrip():
                ev, evec = torch.linalg.eigh(a.cpu())
                return ev.to(a.device), evec.to(a.device)

            slow = max(1, reps // 4)
            rt = timed(roundtrip, slow, 1)
            e_r = rel(w, roundtrip()[0])
            a_cpu = a.cpu()
            cpu = timed(lambda: spectramr_io.eigh(a_cpu), slow, 1)
            print(f"| ({b}, {n}, {n}) | {str(dtype)[6:]} | {native:.3f} | {dev} | {rt:.1f} | "
                  f"{cpu:.1f} | {e_t} / {e_r:.1e} |")  # fmt: skip
            torch.cuda.empty_cache()


def bench_percentile(reps, warmup):
    print(
        "\n| shape | dtype | CUDA entry ms | numpy round trip ms | native CPU (host copy) ms | equal |"
    )
    print("|---|---|---|---|---|---|")
    for shape in PCT_SHAPES:
        for dtype in (torch.float32, torch.float64):
            x = torch.rand(shape, dtype=dtype, generator=torch.Generator().manual_seed(0)).cuda()
            got = spectramr_io.percentile(x, PS)
            cuda = timed(lambda: spectramr_io.percentile(x, PS), reps, warmup)

            def numpy_rt():
                return torch.tensor(np.percentile(x.cpu().numpy(), PS)).to(x.device)

            def native_rt():
                return spectramr_io.percentile(x.cpu(), PS).to(x.device)

            slow = max(1, reps // 4)
            np_ms = timed(numpy_rt, slow, 1)
            nat_ms = timed(native_rt, slow, 1)
            equal = torch.equal(got.cpu(), numpy_rt().cpu())
            print(
                f"| {shape} | {str(dtype)[6:]} | {cuda:.3f} | {np_ms:.1f} | {nat_ms:.1f} | {equal} |"
            )
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(1)
    print(f"# eigh / percentile timings on {torch.cuda.get_device_name()} "
          f"(torch {torch.__version__}, median of {args.reps}, {args.warmup} warm-up, 1 CPU thread)\n")  # fmt: skip
    bench_eigh(args.reps, args.warmup)
    bench_percentile(args.reps, args.warmup)


if __name__ == "__main__":
    main()
