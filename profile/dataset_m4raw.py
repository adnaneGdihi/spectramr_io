"""One pass over an M4Raw-style repetition dataset (single-contrast route, slice records): the
owner ``M4RawRepetitionDataset`` through torch's ``DataLoader`` (worker processes) against the plane
class through ``SubjectsLoader`` (worker threads), 0, 1 and 4 workers, batches returned as lists.

Synthetic data only (a scratch directory under ``$SCRATCH``, removed at the end): ``--patients``
T1 groups of 3 repetitions of ``(slices, coils, H, W)`` complex64. Each configuration runs in a
fresh child; time is the median of 5 passes after one warm-up pass; peak is the child's VmHWM above
its post-import level.

    SCRATCH=<dir> PYTHONPATH=<wheel>:src python native/profile/dataset_m4raw.py [--mode rss]

``--stores`` adds a coil-map store (one ``.pt`` per group, the owner's writer) and a shift store
(``nex_registration: translation``) to both sides; it needs ``--mode none``.
"""

from __future__ import annotations

import argparse
import json
import os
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


def _write(root: Path, patients: int, slices: int, coils: int, h: int, w: int) -> list[str]:
    import h5py
    import numpy as np

    g = np.random.default_rng(0)
    paths = []
    for p in range(patients):
        for r in range(1, 4):
            shape = (slices, coils, h, w)
            k = (g.standard_normal(shape) + 1j * g.standard_normal(shape)).astype(np.complex64)
            path = root / f"{1000 + p}_T1{r:02d}.h5"
            with h5py.File(path, "w") as f:
                f["kspace"] = k
            paths.append(str(path))
    return paths


def _stores(root: Path, paths: list[str], slices: int, coils: int, h: int, w: int) -> None:
    import torch
    from spectramr.data.datasets.m4raw_coil_maps import save_coil_maps
    from spectramr.data.datasets.m4raw_nex_shift_store import shift_key, write_shift_groups
    from spectramr.infrastructure.physics.scan_coil_calibration import DEFAULT_CALIBRATION

    meta = {"format_version": 1, "recipe": "all_reps_mean"}
    meta |= {k: DEFAULT_CALIBRATION[k] for k in ("acs_size", "kernel_size", "eigen_threshold")}
    groups = [paths[i : i + 3] for i in range(0, len(paths), 3)]
    for g in groups:
        maps = torch.randn(slices, coils, h, w, dtype=torch.complex64)
        save_coil_maps(root / "maps" / f"{Path(g[0]).stem[:-2]}.pt", maps, meta)
    shifts = [(0.0, 0.0), (0.4, -0.7), (1.25, 0.3)]
    write_shift_groups(root / "shifts", {shift_key(g): shifts for g in groups})


def child(
    side: str, workers: int, batch: int, paths: list[str], mode: str, target: str, stores: bool
) -> dict:
    import torch

    kw = {"batch_size": batch, "num_workers": workers, "collate_fn": list}
    ds_kw = {
        "single_contrast": True,
        "slice_level_records": True,
        "coil_processing_mode": mode,
        "target_mode": target,
    }
    files = [Path(p) for p in paths]
    if stores:
        root = files[0].parent
        ds_kw |= {"coil_maps_root": root / "maps", "nex_registration": "translation"}
        ds_kw["nex_shift_root"] = root / "shifts"
    if side == "owner":
        from spectramr.data.datasets.m4raw_dataset import M4RawRepetitionDataset
        from torch.utils.data import DataLoader

        persist = {"persistent_workers": True} if workers else {}
        loader = DataLoader(M4RawRepetitionDataset(files, **ds_kw), **kw, **persist)
    else:
        from spectramr.data.plane import SubjectsLoader
        from spectramr.data.plane.datasets import M4RawRepetitionDataset

        loader = SubjectsLoader(M4RawRepetitionDataset(files, **ds_kw), **kw)
    torch.set_num_threads(1)
    base = _vmhwm_mib()
    times = []
    for _ in range(6):
        t0 = time.perf_counter()
        n = sum(len(b) for b in loader)
        times.append(time.perf_counter() - t0)
    ms = statistics.median(times[1:]) * 1e3
    return {
        "side": side,
        "workers": workers,
        "items": n,
        "ms_per_pass": round(ms, 1),
        "items_per_s": round(n / ms * 1e3),
        "peak_mib": round(_vmhwm_mib() - base, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=4)
    ap.add_argument("--slices", type=int, default=18)
    ap.add_argument("--coils", type=int, default=4)
    ap.add_argument("--size", type=int, nargs=2, default=(256, 256))
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--mode", default="none")
    ap.add_argument("--target", default="complex_mean")
    ap.add_argument("--stores", action="store_true")
    ap.add_argument("--child", nargs=4)
    a = ap.parse_args()
    if a.child:
        side, workers, batch, path = a.child
        paths = json.loads(Path(path).read_text())
        out = child(side, int(workers), int(batch), paths, a.mode, a.target, a.stores)
        print(json.dumps(out))
        return
    root = Path(tempfile.mkdtemp(prefix="ds_m4raw_", dir=os.environ.get("SCRATCH")))
    try:
        paths = _write(root, a.patients, a.slices, a.coils, *a.size)
        if a.stores:
            (root / "maps").mkdir()
            _stores(root, paths, a.slices, a.coils, *a.size)
        rec = root / "paths.json"
        rec.write_text(json.dumps(paths))
        for side in ("owner", "plane"):
            for workers in (0, 1, 4):
                args = [side, str(workers), str(a.batch), str(rec)]
                cmd = [sys.executable, __file__, "--child", *args, "--mode", a.mode]
                cmd += ["--target", a.target] + (["--stores"] if a.stores else [])
                run = subprocess.run(cmd, check=True, capture_output=True, text=True)
                print(run.stdout.strip().splitlines()[-1], flush=True)
    finally:
        shutil.rmtree(root)


if __name__ == "__main__":
    main()
