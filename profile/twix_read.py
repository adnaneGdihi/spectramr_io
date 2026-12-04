"""TWIX reader on a synthetic 50 MB VD file: throughput, read syscalls and peak RSS.

The fixture is written by `tests/_twix_synth.py` (16,000 imaging lines x 32 channels x 8 samples,
about 52 MB) under `~/.cache/spectramr_profile/`, outside the repo. Each repetition is a
`read_twix(path)` call (attributes and samples) in a fresh child process, which also reports
its `VmHWM`, the peak RSS of the child. `syscr` from `/proc/self/io` counts the read syscalls one
call makes. Usage: `python native/profile/twix_read.py [--reps 9] [--file PATH]`. Host memory only.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent / "tests"
CACHE = Path.home() / ".cache" / "spectramr_profile"
LINES, CHANNELS, SAMPLES = 16_000, 32, 8

_CHILD = """
import json, re, sys, time
import spectramr_native as n
path, reps = sys.argv[1], int(sys.argv[2])
def syscr():
    return int(re.search(r"syscr:\\s+(\\d+)", open("/proc/self/io").read())[1])
n.read_twix(path)  # warm-up: page cache, first-call costs
times, calls = [], []
for _ in range(reps):
    arr = attrs = None  # the previous result is freed before the next read starts
    before = syscr()
    t0 = time.perf_counter()
    arr, attrs = n.read_twix(path)
    times.append(time.perf_counter() - t0)
    calls.append(syscr() - before)
hwm = int(re.search(r"VmHWM:\\s+(\\d+)", open("/proc/self/status").read())[1])
print(json.dumps({"times": times, "syscr": calls, "vmhwm_kib": hwm, "nbytes": arr.nbytes,
                  "shape": list(arr.shape)}))
"""


def _fixture(path: Path) -> Path:
    if path.exists():
        return path
    sys.path.insert(0, str(TESTS))
    import _twix_synth as synth

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [synth.imaging(CHANNELS, SAMPLES, seed=i) for i in range(LINES)]
    lines.append(synth.Line(flags=("acqend",)))
    synth.write_twix(path, [lines], vd=True)
    return path


def _cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def _floor_kib() -> int:
    """VmHWM of a child that only imports the extension: the RSS every read starts from."""
    code = "import re, spectramr_native\nprint(re.search(r'VmHWM:\\s+(\\d+)', open('/proc/self/status').read())[1])"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return int(r.stdout)


def _child(path: Path, reps: int) -> dict:
    env = {**os.environ, "RAYON_NUM_THREADS": "1"}
    r = subprocess.run(
        [sys.executable, "-c", _CHILD, str(path), str(reps)],
        capture_output=True, text=True, check=True, env=env, timeout=1800,
    )  # fmt: skip
    return json.loads(r.stdout)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--file", type=Path, default=CACHE / "vd_16000x32x8.dat")
    args = ap.parse_args()
    path = _fixture(args.file)
    out = _child(path, args.reps)
    mib = out["nbytes"] / 2**20
    med = statistics.median(out["times"])
    print(
        f"file {path.stat().st_size / 2**20:.1f} MiB  array {out['shape']} complex64 {mib:.1f} MiB"
    )
    print(f"cpu: {_cpu_model()}; reps {args.reps} after one warm-up; RAYON_NUM_THREADS=1")
    print(f"read_twix median {med * 1e3:.1f} ms  ({mib / med:.0f} MiB/s of output)")
    print(f"read syscalls per call (syscr) median {statistics.median(out['syscr']):.0f}")
    print(
        f"child VmHWM {out['vmhwm_kib'] / 1024:.1f} MiB; import-only floor "
        f"{_floor_kib() / 1024:.1f} MiB; read peak above floor "
        f"{(out['vmhwm_kib'] - _floor_kib()) / 1024:.1f} MiB"
    )


if __name__ == "__main__":
    main()
