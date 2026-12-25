"""Decides whether a vendor math library earns a backend on this CPU (run it on AMD hardware).

Times the kernels that have a vendor path, the in-crate Rust code against MKL, and against any
CBLAS / LAPACKE library named on the command line (AOCL: ``--cblas libblis-mt.so --lapacke
libflame.so``). A library is worth a backend where its speed-up over the best existing path is at
least ``MARGIN``, the margin `kernels/fft/route.rs` uses. FFT has no AOCL row: AOCL-FFTW is GPLv2.

    make develop NATIVE_PARITY='--features parity,mkl'   # MKLROOT set; omit `mkl` without MKL
    make vendor-bench ARGS='--cblas /opt/aocl/lib/libblis-mt.so'

Each (path, thread count) runs in its own process, since the backend and the thread count are
fixed once per process. Prints one row per kernel, shape and thread count.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np

MARGIN = 1.10
THREAD_VARS = ("RAYON_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
ROW_MAJOR, NO_TRANS, UPPER = 101, 111, 121  # CBLAS enums


def complex64(*shape: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def hermitian(n: int, count: int) -> np.ndarray:
    a = complex64(count, n, n).astype(np.complex128)
    return a + a.conj().transpose(0, 2, 1)


def crate_cases(m, threads: int):
    for shape in ((8, 256, 256), (16, 320, 320), (32, 640, 368)):
        x, out = complex64(*shape), np.empty(shape, np.complex64)
        yield "fft2c", shape, lambda x=x, out=out: m.fft2c_into(x, out)
    for c, n in ((16, 102400), (32, 235520)):
        x, out = complex64(1, c, n), np.empty((1, c, c), np.complex128)  # (slice, coil, samples)
        yield "gram", (c, n), lambda x=x, out=out: m.coil_gram_into(x, out, threads=threads)
        w, y = complex64(8, c), np.empty((1, 8, n), np.complex64)
        yield "mix", (8, c, n), lambda w=w, x=x, y=y: m.coil_mix_into(w, x, y, threads)
    for n in (32, 128):
        a = hermitian(n, 64)
        w, v = np.empty((64, n)), np.empty((64, n, n), np.complex128)
        yield "eigh", (64, n, n), lambda a=a, w=w, v=v: m.eigh_into(a, w, v, threads)


def cblas_cases(path: str):
    lib = ctypes.CDLL(path)
    one = np.ones(1, np.complex64)
    zero = np.zeros(1, np.complex64)
    for c, n in ((16, 102400), (32, 235520)):
        x = complex64(c, n)
        wide, out = x.astype(np.complex128), np.empty((c, c), np.complex128)

        def gram(wide=wide, out=out, x=x, c=c, n=n):
            wide[...] = x  # the crate's zherk path also widens complex64 first
            lib.cblas_zherk(
                ROW_MAJOR, UPPER, NO_TRANS, c, n, ctypes.c_double(1.0 / n),
                wide.ctypes.data_as(ctypes.c_void_p), n, ctypes.c_double(0.0),
                out.ctypes.data_as(ctypes.c_void_p), c,
            )  # fmt: skip

        yield "gram", (c, n), gram
        w, y = complex64(8, c), np.empty((8, n), np.complex64)

        def mix(w=w, x=x, y=y, c=c, n=n):
            p = [a.ctypes.data_as(ctypes.c_void_p) for a in (one, w, x, zero, y)]
            lib.cblas_cgemm(
                ROW_MAJOR, NO_TRANS, NO_TRANS, 8, n, c, p[0], p[1], c, p[2], n, p[3], p[4], n
            )

        yield "mix", (8, c, n), mix


def lapacke_cases(path: str):
    lib = ctypes.CDLL(path)
    for n in (32, 128):
        a = hermitian(n, 64)
        work, w = np.empty_like(a), np.empty((64, n))

        def eigh(a=a, work=work, w=w, n=n):
            work[...] = a  # zheevd overwrites its input with the vectors
            for k in range(len(a)):
                info = lib.LAPACKE_zheevd(
                    ROW_MAJOR, ctypes.c_char(b"V"), ctypes.c_char(b"U"), n,
                    work[k].ctypes.data_as(ctypes.c_void_p), n,
                    w[k].ctypes.data_as(ctypes.c_void_p),
                )  # fmt: skip
                if info != 0:
                    raise RuntimeError(f"LAPACKE_zheevd returned {info}")

        yield "eigh", (64, n, n), eigh


def worker(args: argparse.Namespace) -> None:
    import spectramr_io as m

    if args.path in ("rust", "mkl"):
        m.set_backend(args.path, "avx2")
        cases = crate_cases(m._native, args.threads[0])
    else:
        lib = args.cblas if args.path == "cblas" else args.lapacke
        cases = (cblas_cases if args.path == "cblas" else lapacke_cases)(lib)
    for kernel, shape, fn in cases:
        fn()
        times = []
        for _ in range(args.reps):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        row = [args.path, kernel, "x".join(map(str, shape)), statistics.median(times) * 1e3]
        print(json.dumps(row), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--cblas", help="CBLAS library to try for the Gram and the coil mixing")
    p.add_argument("--lapacke", help="LAPACKE library to try for the eigendecomposition")
    p.add_argument("--threads", default="1,4,8", type=lambda s: [int(t) for t in s.split(",")])
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--path", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.path:
        return worker(args)
    paths = ["rust", "mkl"] + ["cblas"] * bool(args.cblas) + ["lapacke"] * bool(args.lapacke)
    flags = [f"--reps={args.reps}"]
    flags += [f"--{k}={v}" for k, v in (("cblas", args.cblas), ("lapacke", args.lapacke)) if v]
    with open("/proc/cpuinfo") as fh:
        print(next((ln.strip() for ln in fh if ln.startswith("model name")), "unknown CPU"))
    for t in args.threads:
        ms: dict[tuple[str, str], dict[str, float]] = {}
        for path in paths:
            env = os.environ | dict.fromkeys(THREAD_VARS, str(t))
            cmd = [sys.executable, __file__, f"--path={path}", f"--threads={t}", *flags]
            run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if run.returncode != 0:
                print(f"[{path}] not measured: {run.stderr.strip().splitlines()[-1]}")
            for line in run.stdout.splitlines():
                name, kernel, shape, value = json.loads(line)
                ms.setdefault((kernel, shape), {})[name] = value
        for (kernel, shape), row in ms.items():
            best = min(row, key=row.get)
            others = [v for k, v in row.items() if k != best]
            gain = min(others) / row[best] if others else None
            verdict = f"{best} by {gain:.2f}x" if gain and gain >= MARGIN else "no winner"
            cells = "  ".join(f"{k} {v:9.3f} ms" for k, v in row.items())
            print(f"t={t} {kernel:5} {shape:12} {cells}  -> {verdict}")


if __name__ == "__main__":
    main()
