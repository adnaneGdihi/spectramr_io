"""The reader cache, cold against warm, against the same reads with the cache off.

Fixtures (written to a temp dir, read from the page cache, so this times decode, not disk):
M4Raw-shaped k-space (18, 4, 256, 256) complex64 in the released column chunks (18, 4, 256, 1)
under gzip 4, where one slice decodes every chunk; the rechunked tree's one chunk per slice
(gzip 1 + shuffle), where a slice uses its chunk whole so nothing is cached; and a (256, 256, 96)
int16 volume as `.nii` and `.nii.gz`.

The first configure of a process wins, so every mode runs in its own child: `off` (no budget),
`on` (512 MiB). Rows: `cold` invalidates the file before each timed read; `warm` reads a block
already cached. `loader` runs the column file through a persistent DataLoader with 1 and 4
workers for two epochs and reports slices/s per epoch and each process's peak RSS (VmHWM).
Usage: `python native/profile/read_cache.py [--reps N]` (CPU only; no device).
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BUDGET = 512 << 20
SLICES = 18


def _fixtures(tmp: Path) -> dict[str, str]:
    import h5py
    import nibabel as nib

    sys.path.insert(0, str(HERE))
    from hdf5_read import _kspace

    k = _kspace()
    out = {}
    for name, kw in {
        "col_gzip4": {"chunks": (18, 4, 256, 1), "compression": "gzip", "compression_opts": 4},
        "slice_gzip1_shuffle": {
            "chunks": (1, 4, 256, 256),
            "compression": "gzip",
            "compression_opts": 1,
            "shuffle": True,
        },
    }.items():
        p = tmp / f"{name}.h5"
        with h5py.File(p, "w") as f:
            f.create_dataset("kspace", data=k, **kw)
        out[name] = str(p)
    vol = (np.random.default_rng(0).standard_normal((256, 256, 96)) * 300).astype(np.int16)
    h = nib.Nifti1Header()
    h.set_data_shape(vol.shape)
    h.set_data_dtype(vol.dtype)
    h["vox_offset"] = 352
    raw = h.binaryblock + bytes(4) + vol.tobytes(order="F")
    (tmp / "v.nii").write_bytes(raw)
    (tmp / "v.nii.gz").write_bytes(gzip.compress(raw, 6, mtime=0))
    out["nii"], out["nii_gz"] = str(tmp / "v.nii"), str(tmp / "v.nii.gz")
    return out


def _single(files: dict, mode: str, reps: int) -> dict:
    import spectramr_native as native

    if mode == "on":
        native.reader_cache_configure(BUDGET)
    rows = {}

    def time_it(name, read, invalidate=None, warmup=2):
        samples = []
        for i in range(warmup + reps):
            if invalidate:
                native.reader_cache_invalidate(invalidate)
            t0 = time.perf_counter()
            read(i)
            if i >= warmup:
                samples.append(time.perf_counter() - t0)
        rows[name] = statistics.median(samples) * 1e3

    for tag in ("col_gzip4", "slice_gzip1_shuffle"):
        p = files[tag]
        time_it(f"{tag} slice cold", lambda i: native.read_hdf5(p, "kspace", i % SLICES), p)
        time_it(f"{tag} full cold", lambda i: native.read_hdf5(p, "kspace"), p)
        if mode == "on":
            native.read_hdf5(p, "kspace", 0)
            time_it(f"{tag} slice warm", lambda i: native.read_hdf5(p, "kspace", i % SLICES))
            time_it(f"{tag} full warm", lambda i: native.read_hdf5(p, "kspace"))
    for tag in ("nii", "nii_gz"):
        p = files[tag]
        time_it(f"{tag} slice cold", lambda i: native.read_nifti(p, (Ellipsis, i % 96)), p)
        time_it(f"{tag} full cold", lambda i: native.read_nifti(p), p)
        if mode == "on":
            time_it(f"{tag} slice warm", lambda i: native.read_nifti(p, (Ellipsis, i % 96)))
            time_it(f"{tag} full warm", lambda i: native.read_nifti(p))
    rows["stats"] = native.reader_cache_stats()
    return rows


def _hwm_kib() -> int:
    status = Path("/proc/self/status").read_text()
    return int(status.split("VmHWM:")[1].split()[0])


class _Slices:
    def __init__(self, path: str) -> None:
        self.path = path

    def __len__(self) -> int:
        return SLICES

    def __getitem__(self, i: int):
        import os

        # Imported in both modes, so the peak RSS difference is the cache, not this import.
        import spectramr.data.readers.read_cache  # noqa: F401
        import spectramr_native as native

        native.read_hdf5(self.path, "kspace", i)
        return os.getpid(), _hwm_kib(), native.reader_cache_stats()["bytes_resident"]


def _first(batch):
    return batch[0]


def _loader(files: dict, mode: str, workers: int) -> dict:
    from spectramr.core.dataloader_workers import compose_worker_init
    from spectramr.data.readers.read_cache import ReaderCacheInit, ReaderCachePolicy
    from torch.utils.data import DataLoader

    inits = (ReaderCacheInit(ReaderCachePolicy("ram", BUDGET >> 20)),) if mode == "on" else ()
    loader = DataLoader(
        _Slices(files["col_gzip4"]),
        batch_size=1,
        collate_fn=_first,
        num_workers=workers,
        persistent_workers=True,
        multiprocessing_context="forkserver",
        worker_init_fn=compose_worker_init(*inits),
    )
    epochs, peak = [], {}
    for _ in range(3):
        t0 = time.perf_counter()
        for pid, hwm, resident in loader:
            peak[pid] = (hwm, resident)
        epochs.append(SLICES / (time.perf_counter() - t0))
    return {
        "slices_per_s": epochs,
        "worker_hwm_mib": {p: v[0] >> 10 for p, v in peak.items()},
        "worker_resident_mib": {p: v[1] >> 20 for p, v in peak.items()},
    }


def _floor() -> int:
    code = "import spectramr_native, torch, re; print(re.search(r'VmHWM:\\s+(\\d+)', open('/proc/self/status').read())[1])"
    return (
        int(
            subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, check=True
            ).stdout
        )
        >> 10
    )


def _run_child(args: list[str]) -> dict:
    r = subprocess.run(
        [sys.executable, __file__, *args], capture_output=True, text=True, check=False
    )
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--child", nargs="*")
    a = p.parse_args()
    if a.child:
        kind, files, mode, extra = a.child[0], json.loads(a.child[1]), a.child[2], a.child[3]
        res = (
            _single(files, mode, int(extra))
            if kind == "single"
            else _loader(files, mode, int(extra))
        )
        print(json.dumps(res))
        return
    cpu = subprocess.run(["lscpu"], capture_output=True, text=True, check=False).stdout
    model = next(
        (ln.split(":", 1)[1].strip() for ln in cpu.splitlines() if "Model name" in ln), "?"
    )
    print(f"CPU: {model}; median of {a.reps}, 2 warm-up reads discarded; one niced process")
    with tempfile.TemporaryDirectory(prefix="dCA_bench_") as tmp:
        files = _fixtures(Path(tmp))
        fj = json.dumps(files)
        single = {m: _run_child(["--child", "single", fj, m, str(a.reps)]) for m in ("off", "on")}
        print(f"{'row':34s} {'off ms':>9s} {'on ms':>9s} {'on/off':>7s}")
        for row in single["on"]:
            if row == "stats":
                continue
            off = single["off"].get(row.replace(" warm", " cold"))
            on = single["on"][row]
            print(f"{row:34s} {off:9.3f} {on:9.3f} {off / on:7.2f}x")
        print("stats(on):", single["on"]["stats"])
        print(f"import floor (spectramr_native + torch): {_floor()} MiB")
        for w in (1, 4):
            for m in ("off", "on"):
                print(
                    f"loader workers={w} cache={m}:",
                    _run_child(["--child", "loader", fj, m, str(w)]),
                )


if __name__ == "__main__":
    main()
