"""One pass over a fastMRI-style slice dataset: the owner ``UniversalMRIDataset`` through torch's
``DataLoader`` (worker processes) against the plane class through ``SubjectsLoader`` (worker
threads), 1 and 4 workers, batches of 4 returned as lists (no collate cost on either side).

Synthetic data only (scratch directory, removed at the end). Each configuration runs in a fresh
child; time is the median of 5 passes after one warm-up pass; peak is the child's VmHWM above its
post-import level, and for the owner also the largest worker's peak (``RUSAGE_CHILDREN``).

    PYTHONPATH=<wheel>:src python native/profile/dataset_universal.py [--files 8 --slices 16]
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _vmhwm_mib() -> float:
    with open("/proc/self/status") as f:
        kb = next(int(line.split()[1]) for line in f if line.startswith("VmHWM"))
    return kb / 1024


def _write(root: Path, files: int, slices: int, coils: int, h: int, w: int) -> list[dict]:
    import h5py
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tests.fixtures.m4raw_phantom import header

    records = []
    g = np.random.default_rng(0)
    for i in range(files):
        shape = (slices, coils, h, w)
        k = (g.standard_normal(shape) + 1j * g.standard_normal(shape)).astype(np.complex64)
        path = root / f"file_{i}.h5"
        with h5py.File(path, "w") as f:
            f["kspace"] = k
            f["ismrmrd_header"] = header()
        records += [{"primary_path": str(path), "slice_index": s} for s in range(slices)]
    return records


def child(side: str, workers: int, batch: int, records: list[dict]) -> dict:
    import torch

    kw = {"batch_size": batch, "num_workers": workers, "collate_fn": list}
    if side.startswith("owner"):
        from spectramr.data.datasets.universal_dataset import UniversalMRIDataset
        from torch.utils.data import DataLoader

        persist = {"persistent_workers": True} if workers else {}
        loader = DataLoader(UniversalMRIDataset(records, load_sensitivity=False), **kw, **persist)
    else:
        from spectramr.data.plane import SubjectsLoader
        from spectramr.data.plane.datasets import UniversalMRIDataset

        loader = SubjectsLoader(UniversalMRIDataset(records, load_sensitivity=False), **kw)
    torch.set_num_threads(1)
    base = _vmhwm_mib()
    times = []
    for _ in range(6):
        t0 = time.perf_counter()
        n = sum(len(b) for b in loader)
        times.append(time.perf_counter() - t0)
    assert n == len(records)
    worker = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    ms = statistics.median(times[1:]) * 1e3
    return {
        "side": side,
        "workers": workers,
        "ms_per_pass": round(ms, 1),
        "items_per_s": round(len(records) / ms * 1e3),
        "peak_mib": round(_vmhwm_mib() - base, 1),
        "worker_peak_mib": round(worker, 1) if side.startswith("owner") and workers else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=int, default=8)
    ap.add_argument("--slices", type=int, default=16)
    ap.add_argument("--coils", type=int, default=4)
    ap.add_argument("--size", type=int, nargs=2, default=(64, 64))
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--child", nargs=4)
    a = ap.parse_args()
    if a.child:
        side, workers, batch, path = a.child
        records = json.loads(Path(path).read_text())
        print(json.dumps(child(side, int(workers), int(batch), records)))
        return
    root = Path(tempfile.mkdtemp(prefix="ds_universal_", dir=os.environ.get("SCRATCH")))
    try:
        records = _write(root, a.files, a.slices, a.coils, *a.size)
        rec_path = root / "records.json"
        rec_path.write_text(json.dumps(records))
        for side in ("owner", "owner_native", "plane"):
            env = dict(os.environ)
            # the owner on the library HDF5 reader, or on the Rust one
            env["SPECTRAMR_READER_BACKEND"] = "native" if side == "owner_native" else "python"
            for workers in (0, 1, 4):
                args = [side, str(workers), str(a.batch), str(rec_path)]
                cmd = [sys.executable, __file__, "--child", *args]
                run = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
                out = run.stdout
                print(out.strip().splitlines()[-1], flush=True)
    finally:
        shutil.rmtree(root)


if __name__ == "__main__":
    main()
