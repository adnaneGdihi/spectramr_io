"""Read every tensor of a torch `.pt` file: the native tensor-only reader against
`torch.load(weights_only=True)`, each variant in a fresh child process.

Throughput is the file's tensor bytes over the median wall time of `--reps` reads in one child.
Peak RSS is the child's own `VmHWM` above an import-only child (`VmHWM` restarts at exec, so the
parent's high-water mark does not leak in). `native-keep` holds every array, as `torch.load`
returns the whole dict; `native-stream` drops each array after it is checked, so its peak is about
one tensor. The parent checks that every native array equals torch's bitwise before any timing.

Usage: `nice -n 10 python native/profile/pt_read.py [--mib 128] [--reps 5]` (host memory only).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_IMPORTS = {
    "torch": "import torch",
    "native": "import numpy as np\nimport spectramr_native",
}

# Bodies of `read_all()` in the child; `PATH` is defined at the top of the child.
_BODY = {
    "torch": """\
    sd = torch.load(PATH, weights_only=True)
    return sum(t.numel() * t.element_size() for t in sd.values()), sd
""",
    "native-keep": """\
    keep = {}
    for key, *_ in spectramr_native.list_pt(PATH):
        keep[key] = spectramr_native.read_pt(PATH, key)[0]
    return sum(a.nbytes for a in keep.values()), keep
""",
    "native-stream": """\
    n = 0
    for key, *_ in spectramr_native.list_pt(PATH):
        n += spectramr_native.read_pt(PATH, key)[0].nbytes
    return n, None
""",
}

_CHILD = """\
import json, re, statistics, time
{imports}
PATH = {path}
def read_all():
{body}\
read_all()  # warm the page cache and the lazy imports before timing
times = []
for _ in range({reps}):
    _kept = None  # release the previous read before this one, so the peak is one read's
    t0 = time.perf_counter()
    n, _kept = read_all()
    times.append(time.perf_counter() - t0)
hwm = int(re.search(r"VmHWM:\\s+(\\d+)", open("/proc/self/status").read())[1])
print(json.dumps({{"median_s": statistics.median(times), "hwm_kib": hwm, "bytes": n}}))
"""


def _family(variant: str) -> str:
    return "torch" if variant == "torch" else "native"


def _run(code: str) -> str:
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout


def _child(variant: str, path: Path, reps: int) -> dict:
    code = _CHILD.format(
        imports=_IMPORTS[_family(variant)],
        path=repr(str(path)),
        body=_BODY[variant],
        reps=reps,
    )
    return json.loads(_run(code).strip().splitlines()[-1])


def _floor(family: str) -> int:
    """VmHWM of a child that only imports the family's modules."""
    code = (
        "import re\n"
        f"{_IMPORTS[family]}\n"
        'print(re.search(r"VmHWM:\\s+(\\d+)", open("/proc/self/status").read())[1])\n'
    )
    return int(_run(code).strip())


def _fixture(path: Path, mib: int) -> None:
    import torch

    rng = np.random.default_rng(0)
    side = 2048
    n_f32 = max(1, (mib << 20) // (side * side * 4) - 1)
    sd = {
        f"layer{i}.weight": torch.from_numpy(rng.standard_normal((side, side)).astype(np.float32))
        for i in range(n_f32)
    }
    sd["half"] = torch.from_numpy(rng.standard_normal((side, side)).astype(np.float32)).half()
    sd["index"] = torch.arange(side * 64, dtype=torch.int64).reshape(side, 64)
    torch.save(sd, path)


def _verify(path: Path) -> int:
    """Bitwise equality of every native array with torch's, in this process."""
    import spectramr_native
    import torch

    ref = torch.load(path, weights_only=True)
    checked = 0
    for key, *_ in spectramr_native.list_pt(str(path)):
        got = spectramr_native.read_pt(str(path), key)[0]
        t = ref[key]
        # float16 comes back as its raw 16-bit words, so compare the bits.
        want = t.view(torch.int16).numpy() if t.dtype == torch.float16 else t.numpy()
        if got.shape != want.shape or got.tobytes() != np.ascontiguousarray(want).tobytes():
            raise SystemExit(f"native read of {key!r} differs from torch.load")
        checked += 1
    return checked


def main() -> None:
    ap = argparse.ArgumentParser(description="torch .pt reads: native against torch.load")
    ap.add_argument("--mib", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="pt_read_") as tmp:
        path = Path(tmp) / "fixture.pt"
        _fixture(path, args.mib)
        checked = _verify(path)
        floors = {family: _floor(family) for family in ("torch", "native")}
        print(f"verified {checked} tensors bitwise against torch.load(weights_only=True)")
        print(
            f"file {path.stat().st_size / (1 << 20):.0f} MiB, reps {args.reps}, one niced process"
        )
        print(f"{'reader':<15}{'median s':>10}{'MB/s':>8}{'peak MiB':>10}{'out MiB':>9}")
        for variant in ("torch", "native-keep", "native-stream"):
            row = _child(variant, path, args.reps)
            out_mib = row["bytes"] / (1 << 20)
            peak_mib = (row["hwm_kib"] - floors[_family(variant)]) / 1024
            print(
                f"{variant:<15}{row['median_s']:>10.3f}"
                f"{out_mib / row['median_s']:>8.0f}{peak_mib:>10.0f}{out_mib:>9.0f}"
            )


if __name__ == "__main__":
    main()
