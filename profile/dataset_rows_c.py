"""Items per second and peak memory for port-table rows 35 (``SliceDataset``), 31
(``PngPairedDataset``) and 14 (``load_kspace_volume``'s reads and NEX merge): the owner through
torch's ``DataLoader`` (worker processes) against the plane class through ``SubjectsLoader``
(worker threads), batches returned as lists. Row 14 times the owner's merge against the plane item.
``nifti`` is row 37 on the ``nifti_paired`` route (slice records of ``.nii.gz`` pairs), ``bids``
row 2 (whole ``.nii.gz`` pairs), ``slab`` row 36 (``SliceVolumeDataset``, depth-1 windows over the
``nifti_paired`` whole pairs, cache of 2 volumes).

Synthetic data in a scratch directory. Each configuration runs in a fresh child; time is the median
of 5 passes after one warm-up; peak is the child's VmHWM above its post-import level plus, for the
owner, its largest worker's peak.

    PYTHONPATH=<wheel>:src python native/profile/dataset_rows_c.py SCRATCH_DIR [ROW ...]
"""

from __future__ import annotations

import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _vmhwm_mib() -> float:
    with open("/proc/self/status") as f:
        return next(int(x.split()[1]) for x in f if x.startswith("VmHWM")) / 1024


def _write(root: Path) -> None:
    import h5py
    import numpy as np
    from PIL import Image

    g = np.random.default_rng(0)
    (root / "npy").mkdir(parents=True)
    for i in range(256):
        np.save(root / f"npy/sub-{i:04d}_T1w_slice{i:03d}.npy", g.random((2, 256, 256), np.float32))
    for d in ("A_LRSI", "A_HRSI"):
        (root / d).mkdir()
        for i in range(256):
            Image.fromarray(g.integers(0, 256, (256, 256), np.uint8)).save(root / d / f"{i}.png")
    sys.path.insert(0, str(ROOT))
    from tests.unit.data.datasets.test_kspace_volume_stack import _header

    (root / "h5").mkdir()
    for c in ("T1", "T2"):
        for r in (1, 2, 3):
            k = g.standard_normal((18, 4, 256, 256), np.float32) * (1 + 1j)
            with h5py.File(root / f"h5/2022010101_{c}{r:02d}.h5", "w") as f:
                f["kspace"] = k.astype(np.complex64)
                f["ismrmrd_header"] = np.bytes_(_header(matrix=(256, 256)).encode())


def _write_nifti(root: Path) -> None:
    import nibabel as nib
    import numpy as np

    g = np.random.default_rng(1)
    for field in ("64mT_data", "3T_data"):
        for i in range(16):
            d = root / "bids" / field / f"sub-{i:04d}" / "anat"
            d.mkdir(parents=True)
            x = g.integers(0, 4000, (128, 128, 32), np.int16)
            nib.save(nib.Nifti1Image(x, np.eye(4)), str(d / f"sub-{i:04d}_T1w.nii.gz"))


def _datasets_nifti_shapes(side: str, row: str, root: Path):
    """Rows 28 (``bssfp``), 11 (``fmri``) and 5 (``contrast``): the NIfTI shapes (synthetic)."""
    import nibabel as nib
    import numpy as np

    g = np.random.default_rng(2)
    if row == "bssfp":
        from spectramr.data.datasets import oracle_bssfp_dataset as o
        from spectramr.data.plane.datasets import oracle_bssfp as p

        d = root / "bssfp"
        if not d.exists():
            d.mkdir()
            for i in range(16):
                x = g.standard_normal((128, 128, 8)).astype(np.float32)
                nib.save(nib.Nifti1Image(x, np.eye(4)), str(d / f"stack_{i:03d}.nii.gz"))
            nib.save(
                nib.Nifti1Image(g.random((128, 128)).astype(np.float32), np.eye(4)),
                str(d / "b0.nii.gz"),
            )
        index = o.build_oracle_bssfp_index(d, "stack_*", "b0.nii.gz")
        return (o if side == "owner" else p).OracleBssfpDataset(index)
    if row == "fmri":
        from spectramr.data.datasets import fmri_bold_series_dataset as o
        from spectramr.data.plane.datasets import fmri_bold_series as p

        d = root / "fmri"
        if not d.exists():
            d.mkdir()
            for i in range(8):
                for suffix in ("", "_target"):
                    x = g.standard_normal((64, 64, 16, 40)).astype(np.float32)
                    nib.save(
                        nib.Nifti1Image(x, np.eye(4)), str(d / f"sub-{i:02d}_bold{suffix}.nii.gz")
                    )
        index = [{"volume": str(d / f"sub-{i:02d}_bold.nii.gz")} for i in range(8)]
        kw = {"tr_seconds": 0.72, "phase_encode_axis": -2, "target_source": "sibling"}
        return (o if side == "owner" else p).FMRIBoldSeriesDataset(index, **kw)
    from spectramr.data.datasets import contrast_aware as o
    from spectramr.data.plane.datasets import contrast_aware as p

    index = [
        {"primary_path": r["input"], "target_path": r["target"], "subject_id": r["subject"]}
        for r in _bids_index(root)
    ]
    ulf = o.ContrastConfig(name="ULF", keywords=["64mt"])
    hf = o.ContrastConfig(name="HF", keywords=["3t"])
    return (o if side == "owner" else p).ContrastAwarePairedDataset(index, ulf, hf)


def _bids_index(root: Path):
    from spectramr.data.datasets.bids_paired_dataset import build_bids_paired_index

    return build_bids_paired_index(root / "bids", contrasts=("T1w",))


def _datasets(side: str, row: str, root: Path):
    if row in ("bssfp", "fmri", "contrast"):
        return _datasets_nifti_shapes(side, row, root)
    if row in ("nifti", "bids", "slab"):
        from spectramr.data.datasets.bids_paired_dataset import build_bids_paired_index

        index = build_bids_paired_index(root / "bids", contrasts=("T1w",))
        if row == "bids":
            from spectramr.data.datasets import bids_paired_dataset as o
            from spectramr.data.plane.datasets import bids_paired as p

            return (o if side == "owner" else p).BidsPairedDataset(index)
        from spectramr.data.datasets import universal_dataset as o
        from spectramr.data.plane.datasets import universal as p

        recs = [
            {"primary_path": r["input"], "target_path": r["target"], "slice_index": k}
            for r in index
            for k in range(32)
        ]
        kw = {"io_strategy": "nifti", "paired_io_strategy": "nifti", "load_sensitivity": False}
        if row == "slab":
            from spectramr.data.datasets import slice_dataset as ow
            from spectramr.data.plane.datasets import slice_volume as pw

            whole = [{k: v for k, v in r.items() if k != "slice_index"} for r in recs[::32]]
            base = (o if side == "owner" else p).UniversalMRIDataset(whole, **kw)
            return (ow if side == "owner" else pw).SliceVolumeDataset(base)
        return (o if side == "owner" else p).UniversalMRIDataset(recs, **kw)
    if row == "slice":
        from spectramr.data.datasets import slice_dataset as o
        from spectramr.data.plane.datasets import slice_npy as p

        return (o if side == "owner" else p).SliceDataset(str(root / "npy"))
    if row == "png":
        from spectramr.data.datasets import png_paired_dataset as o
        from spectramr.data.plane.datasets import png_paired as p

        index = o.build_png_paired_index(root)
        return (o if side == "owner" else p).PngPairedDataset(index)
    from spectramr.data.datasets.contrast_grid import discover_m4raw_grid

    return discover_m4raw_grid(root / "h5", contrasts=["T1", "T2"], max_contrasts=2).keys


def child(side: str, row: str, workers: int, root: Path) -> dict:
    import torch

    torch.set_num_threads(1)
    ds = _datasets(side, row, root)
    base = _vmhwm_mib()
    if row == "kspace":
        from spectramr.data.datasets import kspace_volume_stack as o
        from spectramr.data.plane.datasets.kspace_volume import KspaceVolumeDataset
        from spectramr.infrastructure.physics.m4raw_pseudo_gt import nex_merge

        def run() -> int:
            for key in ds:
                if side == "owner":
                    nex_merge(
                        [o._as_volume(o.load_kspace_from_h5(p), p) for p in key.paths], key.paths
                    )
                else:
                    KspaceVolumeDataset([key])[0]
            return len(ds)
    else:
        from spectramr.data import plane as P

        owner = torch.utils.data.DataLoader(
            ds, batch_size=4, num_workers=workers, collate_fn=list, persistent_workers=workers > 0
        )

        def run() -> int:
            # The plane loader is built per pass, as in the measured run.
            kw = {"batch_size": 4, "num_workers": workers, "collate_fn": list}
            loader = owner if side == "owner" else P.SubjectsLoader(ds, **kw)
            return sum(len(b) for b in loader)

    run()
    times = []
    for _ in range(5):
        t = time.perf_counter()
        n = run()
        times.append(time.perf_counter() - t)
    med = statistics.median(times)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    return {"items_s": n / med, "peak_mib": _vmhwm_mib() - base, "worker_peak_mib": kids}


def main() -> None:
    root = Path(sys.argv[1])
    if not root.exists():
        _write(root)
    if not (root / "bids").exists():
        _write_nifti(root)
    for row in sys.argv[2:] or (
        "slice",
        "png",
        "kspace",
        "nifti",
        "bids",
        "bssfp",
        "fmri",
        "contrast",
    ):
        for side in ("owner", "plane"):
            for workers in (0,) if row == "kspace" else (0, 4):
                args = [sys.executable, __file__, "--child", side, row, str(workers), str(root)]
                out = json.loads(
                    subprocess.run(args, capture_output=True, text=True, check=True).stdout
                )
                print(row, side, workers, {k: round(v, 1) for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        print(json.dumps(child(sys.argv[2], sys.argv[3], int(sys.argv[4]), Path(sys.argv[5]))))
    else:
        main()
