"""Report what this machine can build and run for the native data plane.

    python doctor.py                   # exit 1 only if a REQUIRED item is missing

REQUIRED items are what a source build needs (rustc, cargo, maturin, a C compiler, Python
3.12+). Everything else is reported as present/absent and never inferred: nvcc matters only
for the optional ``cuda`` feature, and the MKL lines answer whether torch already ships a copy
that a Rust extension must share instead of loading a second one.
"""

import glob
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def run(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        return ""


def tool(name: str) -> str | None:
    path = shutil.which(name, path=os.environ.get("PATH", "") + f":{Path.home()}/.cargo/bin")
    return path


def main() -> int:
    missing = []
    rows: list[tuple[str, str, str]] = []

    def req(label: str, value: str | None) -> None:
        rows.append(("REQUIRED", label, value or "ABSENT"))
        if not value:
            missing.append(label)

    def opt(label: str, value: str | None) -> None:
        rows.append(("optional", label, value or "absent"))

    req("python>=3.12", platform.python_version() if sys.version_info >= (3, 12) else None)
    for name in ("rustc", "cargo", "maturin"):
        path = tool(name)
        req(name, f"{run(path, '--version')} ({path})" if path else None)
    req("C compiler", tool("cc") or tool("gcc"))
    opt("nvcc (cuda feature)", tool("nvcc"))
    opt(
        "nvidia-smi",
        run("nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader") or None,
    )
    opt("glibc", run("ldd", "--version").splitlines()[0] if tool("ldd") else None)
    flags = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    opt(
        "cpu simd",
        " ".join(f for f in ("avx2", "avx512f", "avx512bw", "fma") if f in flags) or None,
    )
    opt("L2/L3", " | ".join(x for x in run("lscpu").splitlines() if "L2" in x or "L3" in x) or None)
    try:
        import torch

        opt(
            "torch",
            f"{torch.__version__} cuda {torch.version.cuda} mkl {torch.backends.mkl.is_available()}",
        )
        opt("torch arch list", " ".join(torch.cuda.get_arch_list()) or None)
        libs = sorted(
            Path(p).name for p in glob.glob(str(Path(torch.__file__).parent / "lib" / "*mkl*"))
        )
        opt("MKL shipped in torch/lib", ", ".join(libs) or None)
    except ImportError as exc:
        opt("torch", f"not importable ({exc})")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        opt(key, os.environ.get(key))
    width = max(len(r[1]) for r in rows)
    for kind, label, value in rows:
        print(f"{kind:<9} {label:<{width}}  {value}")
    if missing:
        print(f"\nMISSING REQUIRED: {', '.join(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
