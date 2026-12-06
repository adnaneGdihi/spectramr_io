"""Owner (``WriterService("python")``) vs plane writer: MiB/s and peak RSS per case.

Each (case, side) runs in its own child process, so ``ru_maxrss`` is that writer's peak alone
(the owner's includes its torch import). MiB/s is input bytes over the median wall time of
``--reps`` writes after one warm-up. Inputs: a 320x320x32 float32 volume and a (16, 320, 320)
complex64 k-space volume (``k_export``: written twice, as pred and target, plus a uint8 mask; the
MiB/s counts one copy); ``cast_*`` is ``WriterService.cast`` of the volume (no file). Writes go to
``--out`` (not /tmp, which is a small tmpfs here).

usage: python native/profile/writers_bench.py --out DIR [--reps 7] [--cases vol_nii,...]
"""

from __future__ import annotations

import argparse
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SUFFIX = {
    "vol_nii": ".nii",
    "vol_niigz": ".nii.gz",
    "vol_npy": ".npy",
    "k_npy": ".npy",
    "k_npz": ".npz",
    "k_h5": ".h5",
    "k_export": ".h5",
    "cast_i16": "",
    "cast_f16": "",
}


def _input(case: str) -> np.ndarray:
    r = np.random.default_rng(0)
    if case.startswith(("vol", "cast")):
        return r.standard_normal((320, 320, 32)).astype(np.float32)
    shape = (16, 320, 320)
    return (r.standard_normal(shape) + 1j * r.standard_normal(shape)).astype(np.complex64)


def _export(side: str, path: Path, a: np.ndarray):
    """``write_kspace_volume``: pred and target (C, H, W, 1) complex64, mask (H, W, 1), gzip 1."""
    pred = a[..., None]
    mask = (np.abs(a[0]) > 1).astype(np.uint8)[..., None]
    attrs = {"rung": "R4", "file_id": "f", "applied": "{}"}
    if side == "owner":
        from spectramr.data.writers.kspace_export import write_kspace_volume

        return lambda: write_kspace_volume(path, pred, pred, mask, attrs)
    import spectramr_native as native

    arrays = {"pred": pred, "target": pred, "mask": mask}
    return lambda: native.write_h5(
        path, arrays, compression="gzip", compression_opts=1, attrs=attrs
    )


def _call(case: str, side: str, path: Path, a: np.ndarray):
    suffix = SUFFIX[case]
    if case == "k_export":
        return _export(side, path, a)
    if case.startswith("cast"):
        dtype = {"cast_i16": "int16", "cast_f16": "float16"}[case]
        if side == "owner":
            from spectramr.data.writers.service import WriterService

            return lambda: WriterService.cast(a, dtype)
        import spectramr_native as native

        return lambda: native.cast_output(a, dtype)
    if side == "owner":
        from spectramr.data.writers.service import WriterService

        w = WriterService("python")
        if suffix in (".npy", ".npz", ".h5"):
            return lambda: w.write_arrays(path, {"data": a})
        return lambda: w.write_volume(path, a, np.eye(4))
    import spectramr_native as native

    if suffix == ".npz":
        return lambda: native.write_npz(path, {"data": a})
    if suffix == ".h5":
        return lambda: native.write_h5(path, {"data": a})
    if suffix == ".npy":
        return lambda: native.write_npy(path, a)
    level = 1 if suffix == ".nii.gz" else None
    return lambda: native.write_nifti(path, a, np.eye(4), gzip_level=level)


def _child(case: str, side: str, out: Path, reps: int) -> None:
    a = _input(case)
    path = out / f"{case}_{side}{SUFFIX[case]}"
    call = _call(case, side, path, a)
    call()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        call()
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(
        f"{case:10s} {side:6s} {a.nbytes / 2**20 / med:7.0f} MiB/s {med * 1e3:8.1f} ms "
        f"peak {rss:5.0f} MiB size {path.stat().st_size if path.exists() else 0}"
    )


def _cpu() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--cases", default=",".join(SUFFIX))
    p.add_argument("--child", nargs=2, metavar=("CASE", "SIDE"), help=argparse.SUPPRESS)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.child:
        _child(*args.child, args.out, args.reps)
        return
    print(f"cpu: {_cpu()}")
    for case in args.cases.split(","):
        if case not in SUFFIX:
            raise SystemExit(f"unknown case {case!r}; known: {', '.join(SUFFIX)}")
        for side in ("owner", "plane"):
            cmd = [
                sys.executable,
                __file__,
                "--out",
                str(args.out),
                "--reps",
                str(args.reps),
                "--child",
                case,
                side,
            ]
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
