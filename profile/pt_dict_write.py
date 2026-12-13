"""``write_pt`` against ``torch.save`` and ``read_pt_dict`` against ``torch.load`` on an M4Raw-like
coil-map store (``maps`` complex64 + a ``meta`` dict), each in one process, median of ``--reps``.

Reads are timed with a warm page cache (the same file read repeatedly), writes to the directory
given by ``--dir`` (default: the system temp dir; pass a path on the filesystem you care about).
The parent checks the native output loads bitwise equal before any timing. Host memory only.

Usage: ``python native/profile/pt_dict_write.py [--shape 16 256 256] [--coils 4] [--reps 7]``.
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

import spectramr_io as native
import torch

META = {
    "format_version": 1,
    "acs_size": 24,
    "eigen_threshold": 0.95,
    "file_id": "2022061001_T1",
    "source_files": ["a_T101.h5", "a_T102.h5", "a_T103.h5"],
    "device": "cpu",
}


def median(fn, reps: int) -> float:
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", type=int, nargs=3, default=[16, 256, 256])
    ap.add_argument("--coils", type=int, default=4)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--dir", default=None)
    a = ap.parse_args()
    g = torch.Generator().manual_seed(0)
    shape = (a.shape[0], a.coils, *a.shape[1:])
    maps = torch.randn(shape, generator=g, dtype=torch.complex64)
    store = {"maps": maps, "meta": {**META, "shape": list(shape)}}
    np_store = {"maps": maps.numpy(), "meta": store["meta"]}
    with tempfile.TemporaryDirectory(dir=a.dir) as d:
        d = Path(d)
        native.write_pt(d / "n.pt", np_store)
        torch.save(store, d / "t.pt")
        got = torch.load(d / "n.pt", weights_only=True)
        assert torch.equal(got["maps"], maps) and got["meta"] == store["meta"]
        back = native.read_pt_dict(d / "t.pt")
        assert back["maps"].tobytes() == maps.numpy().tobytes() and back["meta"] == store["meta"]
        mib = maps.numel() * 8 / 2**20
        rows = {
            "torch.save": median(lambda: torch.save(store, d / "t.pt"), a.reps),
            "write_pt (numpy)": median(lambda: native.write_pt(d / "n.pt", np_store), a.reps),
            "write_pt (torch)": median(lambda: native.write_pt(d / "n.pt", store), a.reps),
            "torch.load": median(lambda: torch.load(d / "t.pt", weights_only=True), a.reps),
            "torch.load mmap": median(
                lambda: torch.load(d / "t.pt", weights_only=True, mmap=True), a.reps
            ),
            "read_pt_dict": median(lambda: native.read_pt_dict(d / "t.pt"), a.reps),
            "read_pt_dict (native file)": median(lambda: native.read_pt_dict(d / "n.pt"), a.reps),
        }
    print(f"maps {shape} complex64 = {mib:.1f} MiB, torch {torch.__version__}, reps {a.reps}")
    for name, s in rows.items():
        print(f"{name:28s} {s * 1e3:9.2f} ms  {mib / s:9.0f} MiB/s")


if __name__ == "__main__":
    main()
