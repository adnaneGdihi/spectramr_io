"""BART `.cfl` and MATLAB v5 reads: the Rust readers against numpy and scipy, throughput and peak RSS.

Two fixtures, written once into a temp dir and read from the page cache:
- `cfl full`: a 256x256x32 complex64 BART pair (16 MiB), the whole array. The baseline is
  `np.fromfile` reshaped Fortran-ordered, the smallest Python path to the same array.
- `mat v5 compressed slice`: a zlib-compressed (`do_compression=True`) 256x256x64 float32 variable,
  one slice along the last axis. The baseline is `scipy.io.loadmat`, which inflates the whole
  variable before the slice is taken.

Every measurement runs in a fresh child process, because VmHWM restarts at exec. Throughput is the
median of `--reps` timed reads after `--warmup` discarded reads. Peak RSS is the child's VmHWM minus
the VmHWM of an import-only child. The Python baselines are numpy and scipy; the BART oracle
`spectramr.data.io_strategies.BartCflStrategy` needs torch and is not used here.

    nice -n 10 python native/profile/cfl_mat_vs_python.py [--reps 7] [--warmup 2]
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

MIB = 2**20
CFL_DIMS = (256, 256, 32)
MAT_SHAPE = (256, 256, 64)

_CHILD = """
import re, statistics, time
import numpy as np
{imports}
PATH, MODE, REPS, WARMUP = {path!r}, {mode!r}, {reps}, {warmup}
def call():
    if MODE == "floor":
        return None
    if MODE == "numpy cfl full":
        return np.fromfile(PATH + ".cfl", dtype=np.complex64).reshape({dims}, order="F")
    if MODE == "rust cfl full":
        return n.read_cfl(PATH)[0]
    if MODE == "scipy mat slice":
        return loadmat(PATH + ".mat", variable_names=["v"])["v"][..., 3]
    if MODE == "rust mat slice":
        return n.read_mat(PATH + ".mat", "v", (Ellipsis, 3))[0]
    raise SystemExit(MODE)
for _ in range(WARMUP):
    call()
times, out = [], None
for _ in range(REPS):
    t0 = time.perf_counter()
    out = call()
    times.append(time.perf_counter() - t0)
hwm = int(re.search(r"VmHWM:\\s+(\\d+)", open("/proc/self/status").read())[1])
nbytes = 0 if out is None else int(np.asarray(out).nbytes)
print(statistics.median(times), hwm, nbytes)
"""

CASES = [
    ("cfl full", "numpy cfl full", "rust cfl full"),
    ("mat v5 compressed slice", "scipy mat slice", "rust mat slice"),
]


def write_fixtures(tmp: Path) -> Path:
    from scipy.io import savemat

    rng = np.random.default_rng(0)
    base = tmp / "arr"
    dims = list(CFL_DIMS) + [1] * (16 - len(CFL_DIMS))
    base.with_suffix(".hdr").write_text("# Dimensions\n" + " ".join(map(str, dims)) + "\n")
    cfl = rng.standard_normal(CFL_DIMS) + 1j * rng.standard_normal(CFL_DIMS)
    cfl.astype(np.complex64).ravel(order="F").tofile(base.with_suffix(".cfl"))
    v = rng.standard_normal(MAT_SHAPE).astype(np.float32)
    savemat(tmp / "v.mat", {"v": v}, do_compression=True, format="5")
    return base


def child(imports: str, path: str, mode: str, reps: int, warmup: int) -> tuple[float, int, int]:
    code = _CHILD.format(
        imports=imports,
        path=path,
        mode=mode,
        reps=reps,
        warmup=warmup,
        dims=CFL_DIMS,
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    secs, hwm, nbytes = r.stdout.split()
    return float(secs), int(hwm), int(nbytes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()
    imports = "import spectramr_native as n\nfrom scipy.io import loadmat"
    tmp = Path(tempfile.mkdtemp(prefix="cfl_mat_vs_python_"))
    try:
        base = write_fixtures(tmp)
        path = str(base)
        mat_path = str(tmp / "v")
        floor = child(imports, path, "floor", 1, 0)[1]
        print(f"import-only VmHWM floor: {floor / 1024:.1f} MiB  (median of {args.reps} reps)")
        print(
            f"{'case':<26}{'output MiB':>11}{'python ms':>11}{'MiB/s':>8}"
            f"{'rust ms':>9}{'MiB/s':>8}{'python +MiB':>13}{'rust +MiB':>11}"
        )
        for label, py_mode, rs_mode in CASES:
            target = mat_path if label.startswith("mat") else path
            py_s, py_hwm, nbytes = child(imports, target, py_mode, args.reps, args.warmup)
            rs_s, rs_hwm, rs_bytes = child(imports, target, rs_mode, args.reps, args.warmup)
            assert rs_bytes == nbytes, (label, rs_bytes, nbytes)
            print(
                f"{label:<26}{nbytes / MIB:>11.2f}"
                f"{py_s * 1e3:>11.1f}{nbytes / MIB / py_s:>8.0f}"
                f"{rs_s * 1e3:>9.1f}{nbytes / MIB / rs_s:>8.0f}"
                f"{(py_hwm - floor) / 1024:>13.1f}{(rs_hwm - floor) / 1024:>11.1f}"
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
