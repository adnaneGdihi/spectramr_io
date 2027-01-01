"""Items/s and peak RSS of the M4Raw dataset classes, owner against plane, over two file layouts.

Configurations: ``M4RawRepetitionDataset`` slice records under ``rss`` + ``phase_aligned_mean``,
(``rep_random``) with ``input_repetition: random`` and ``phase_encode_axis: -1``, (``rep_first``)
the fixed input without the axis; ``M4RawTripletDataset`` with no views (``tri_none``) and drawn
views (``tri_drawn``). Layouts: ``contig`` (one contiguous dataset) and ``colgz`` (the released
M4Raw files' column chunks ``(18, 4, 256, 1)`` under gzip 4). The plane runs with the native read
cache off and on (512 MiB); the owner reads through h5py, which the cache does not reach.

Synthetic data only, in a scratch directory under ``$SCRATCH`` removed at the end: 4 groups of 3
repetitions of ``(18, 4, 256, 256)`` complex64, and 4 triplet subjects. Each row runs in a fresh
child: one warm-up pass dropped, the median of ``--passes``; peak RSS is the child's ``ru_maxrss``
plus its worker processes' (owner), in MiB.

    SCRATCH=<dir> PYTHONPATH=<wheel>:src python native/profile/dataset_m4raw_matrix.py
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

S, C, H, W = 18, 4, 256, 256
LAYOUTS = {
    "contig": {},
    "colgz": {"chunks": (S, C, H, 1), "compression": "gzip", "compression_opts": 4},
}
CONFIGS = ("rep_first", "rep_random", "tri_none", "tri_drawn")
ROOT_SEED = 13


def _kspace(g):
    import numpy as np

    shape = (S, C, H, W)
    k = (g.standard_normal(shape) + 1j * g.standard_normal(shape)).astype(np.complex64)
    k[..., 96:160, 96:160] += 30.0
    return k


def _write(root: Path, layout: str) -> None:
    import h5py
    import numpy as np
    from tests.unit.data.datasets.test_m4raw_triplet_dataset import _PROTO, _header

    g = np.random.default_rng(0)
    kw = LAYOUTS[layout]
    (root / "rep").mkdir()
    for p in range(4):
        for r in range(1, 4):
            with h5py.File(root / "rep" / f"{1000 + p}_T1{r:02d}.h5", "w") as f:
                f.create_dataset("kspace", data=_kspace(g), **kw)
    for sub in ("A", "B"):
        (root / sub / "split").mkdir(parents=True)
    for s in range(4):
        for name, contrast, sub, registered in (
            (f"s{s}_T100.h5", "T1", "A", False),
            (f"s{s}_T200.h5", "T2", "A", True),
            (f"s{s}_FLAIR00.h5", "FLAIR", "B", True),
        ):
            with h5py.File(root / sub / "split" / name, "w") as f:
                f.create_dataset("kspace", data=_kspace(g), **kw)
                f["ismrmrd_header"] = np.bytes_(_header(_PROTO[contrast]).encode())
                f.attrs["nex_average_count"] = 3
                f.attrs["nex_average_mode"] = "phase_aligned_mean"
                f.attrs["nex_registration"] = "translation"
                if registered:
                    f.attrs["registration_valid_slices"] = np.ones(S, bool)


def _dataset(side: str, config: str, root: Path):
    if config.startswith("rep"):
        kw = {
            "single_contrast": True,
            "slice_level_records": True,
            "coil_processing_mode": "rss",
            "target_mode": "phase_aligned_mean",
        }
        if config == "rep_random":
            kw |= {"input_repetition": "random", "phase_encode_axis": -1}
        files = sorted((root / "rep").glob("*.h5"))
        if side == "owner":
            from spectramr.data.datasets.m4raw_dataset import M4RawRepetitionDataset
        else:
            from spectramr.data.plane.datasets import M4RawRepetitionDataset
        return M4RawRepetitionDataset(files, **kw)
    from spectramr.data.datasets import m4raw_triplet_dataset as owner
    from spectramr.data.plane_spec.contrastive_views import ContrastiveViews

    views = None
    if config == "tri_drawn":
        ids = {"T1": 0, "T2": 1, "FLAIR": 2}
        views = ContrastiveViews(ids, positive="co_registered_subject", deterministic=False)
    if side == "owner":
        return owner.M4RawTripletDataset(root / "A", root / "B", "split", views)
    from spectramr.data.plane.datasets.m4raw_triplet import M4RawTripletDataset

    return M4RawTripletDataset(root / "A", root / "B", "split", views)


def _rss_mib() -> float:
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return (own + kids) / 1024


def child(side: str, config: str, workers: int, cache: str, root: Path, passes: int) -> dict:
    import torch

    torch.set_num_threads(1)
    if cache == "on":
        from spectramr.data.readers.read_cache import ReaderCachePolicy, configure_reader_cache

        configure_reader_cache(ReaderCachePolicy("ram", 512))
    ds = _dataset(side, config, root)
    kw = {"batch_size": 4, "num_workers": workers, "collate_fn": list}
    if side == "owner":
        from torch.utils.data import DataLoader

        persist = {"persistent_workers": True} if workers else {}
        loader = DataLoader(ds, **kw, **persist)
        scope = None
    else:
        from spectramr.data.plane import SubjectsLoader
        from spectramr_io.subjects.draws import draw_scope

        loader = SubjectsLoader(ds, **kw)
        scope = draw_scope
    times, n = [], 0
    for p in range(passes + 1):
        t0 = time.perf_counter()
        if scope is None:
            n = sum(len(b) for b in loader)
        else:
            with scope("run", pass_index=p, seed=ROOT_SEED):
                n = sum(len(b) for b in loader)
        times.append(time.perf_counter() - t0)
    s = statistics.median(times[1:])
    return {"items": n, "items_per_s": round(n / s, 1), "peak_mib": round(_rss_mib())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--child", nargs=5)
    a = ap.parse_args()
    if a.child:
        side, config, workers, cache, root = a.child
        out = child(side, config, int(workers), cache, Path(root), a.passes)
        print(json.dumps(out))
        return
    with open("/proc/cpuinfo") as f:
        cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    print(json.dumps({"cpu": cpu, "passes": a.passes}), flush=True)
    for layout in LAYOUTS:
        root = Path(tempfile.mkdtemp(prefix=f"m4m_{layout}_", dir=os.environ.get("SCRATCH")))
        try:
            _write(root, layout)
            for config in CONFIGS:
                for side, cache in (("owner", "off"), ("plane", "off"), ("plane", "on")):
                    for workers in (0, 1, 4):
                        args = [side, config, str(workers), cache, str(root)]
                        cmd = [sys.executable, __file__, "--passes", str(a.passes), "--child"]
                        run = subprocess.run(cmd + args, capture_output=True, text=True)
                        row = {"layout": layout, "config": config, "side": side, "cache": cache}
                        row["workers"] = workers
                        if run.returncode:
                            row["error"] = run.stderr.strip().splitlines()[-1][:160]
                        else:
                            row |= json.loads(run.stdout.strip().splitlines()[-1])
                        print(json.dumps(row), flush=True)
        finally:
            shutil.rmtree(root)


if __name__ == "__main__":
    main()
