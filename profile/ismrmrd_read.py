"""ISMRMRD read: the native reader against ismrmrd-python and a plain h5py read, same file.

The file is written like ismrmrd-python writes it (chunked `data` table, vlen float32 payloads)
and mixes noise and calibration lines with the imaging lines. Each path returns the imaging
acquisitions cropped by discard as complex64 `[acq, channel, sample]`:

- native: `spectramr_io.read_ismrmrd`;
- ismrmrd-python: `Dataset.read_acquisition` per row, flag test, crop, `np.stack`;
- h5py: `f[...]["data"][:]`, numpy flag filter, crop, stack (what the retired reader read).

Throughput is the median of `--reps` timed reads after one warm-up, in one niced process, from the
page cache. Peak RSS is `VmHWM` of a fresh child per path, minus that path's import-only child.
Usage: `nice -n 19 python native/profile/ismrmrd_read.py [--acq 256 --coils 32 --samples 512]`
with ismrmrd-python importable (it is only an oracle; nothing in src/ imports it).
"""

import argparse
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import ismrmrd_helpers as T
from spectramr_io.testing import ismrmrd as W

_PATHS = {
    "native": "import numpy as np, spectramr_io as n\ndef read(p):\n    return n.read_ismrmrd(p)[0]\n",
    "ismrmrd-python": (
        "import numpy as np, ismrmrd\n"
        "from ismrmrd_helpers import oracle_keeps\n"
        "def read(p):\n"
        "    ds = ismrmrd.Dataset(p, 'dataset', create_if_needed=False)\n"
        "    out = [a.data[:, a.discard_pre : a.number_of_samples - a.discard_post]\n"
        "           for a in (ds.read_acquisition(i) for i in range(ds.number_of_acquisitions()))\n"
        "           if oracle_keeps(a)]\n"
        "    ds.close()\n"
        "    return np.stack(out)\n"
    ),
    "h5py": (
        "import h5py, numpy as np\n"
        "def read(p):\n"
        "    with h5py.File(p, 'r') as f:\n"
        "        t = f['dataset/data'][:]\n"
        "    h = t['head']; fl = h['flags']\n"
        "    keep = np.flatnonzero((fl & np.uint64((1 << 18) | (1 << 19))) == 0)\n"
        "    return np.stack([t['data'][i].view(np.complex64).reshape(h['active_channels'][i], -1)\n"
        "                     [:, h['discard_pre'][i] : h['number_of_samples'][i] - h['discard_post'][i]]\n"
        "                     for i in keep])\n"
    ),
}

_CHILD = """
import re, sys
sys.path.insert(0, {tests!r})
{code}
{call}
hwm = re.search(r"VmHWM:\\s+(\\d+)", open("/proc/self/status").read())[1]
print(hwm)
"""


def _hwm_kib(code: str, call: str) -> int:
    src = _CHILD.format(tests=str(Path(T.__file__).parent), code=code, call=call)
    r = subprocess.run([sys.executable, "-c", src], capture_output=True, text=True, check=True)
    return int(r.stdout.split()[-1])


def fixture(path: Path, n_acq: int, coils: int, samples: int) -> None:
    rows = [((W.NOISE,), 0, 0)] + [((W.CAL,), 8, 8)] * 4 + [((), 8, 8)] * n_acq
    acq = W.acquisitions(rows=rows, ns=samples, nc=coils, channels=tuple(range(coils)), td=0)
    W.write(path, *acq, chunked=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acq", type=int, default=256)
    ap.add_argument("--coils", type=int, default=32)
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--reps", type=int, default=7)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="dIS_prof_") as tmp:
        p = str(Path(tmp) / "k.h5")
        fixture(Path(p), a.acq, a.coils, a.samples)
        size = Path(p).stat().st_size
        ref = None
        print(f"file {size / 2**20:.1f} MiB, {a.acq} imaging + 5 other acquisitions")
        for name, code in _PATHS.items():
            ns: dict = {}
            exec(code, ns)
            out = ns["read"](p)  # warm-up
            ref = out if ref is None else ref
            assert out.tobytes() == ref.tobytes(), f"{name} disagrees with native"
            ts = []
            for _ in range(a.reps):
                t0 = time.perf_counter()
                ns["read"](p)
                ts.append(time.perf_counter() - t0)
            med = statistics.median(ts)
            hwm = _hwm_kib(code, f"out = read({p!r})") - _hwm_kib(code, "")
            print(f"{name:15s} {med * 1e3:8.1f} ms  {out.shape[0] / med:9.0f} acq/s  "
                  f"{out.nbytes / 2**20 / med:8.1f} MiB/s  peak +{hwm / 1024:6.1f} MiB "
                  f"(out {out.nbytes / 2**20:.1f} MiB)")  # fmt: skip
        cpu = re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())
        print("cpu:", cpu[1] if cpu else "?")


if __name__ == "__main__":
    main()
