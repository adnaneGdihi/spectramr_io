"""NIfTI read, Python reader (nibabel + decode) vs the native Rust reader.

Fixtures: a 256x256x96 smooth phantom plus noise, int16 (scaled, slope 0.5) and float32, each as
`.nii.gz` (one gzip member, level 6) and `.nii`. Rows: the full volume and one slice
`(Ellipsis, 48)` through `readers/nifti.py::read_nifti` (the loader's path) and through
`spectramr_native.read_nifti` / `read_nifti_into` (a reused Fortran buffer). Every native row is
checked bit for bit against the Python reader first. The fixtures sit in the OS page cache, so
this times inflate + decode, not disk.
"""

import gzip
import shutil
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from _harness import Recorder, bench, load_native, parse_args, resolve_device
from spectramr.data.readers.nifti import read_nifti as python_read
from spectramr.data.readers.registry import Selector

SHAPE = (256, 256, 96)
SLICE = (Ellipsis, 48)


def _volume(dtype) -> np.ndarray:
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, n) for n in SHAPE), indexing="ij")
    vol = np.exp(-(x**2 + y**2 + z**2) * 3) * 2000
    vol += np.random.default_rng(0).standard_normal(SHAPE) * 20
    return vol.astype(dtype)


def _write(path: Path, data: np.ndarray, slope: float) -> None:
    h = nib.Nifti1Header()
    h.set_data_shape(data.shape)
    h.set_data_dtype(data.dtype)
    h["pixdim"][1:4] = (0.9, 0.9, 1.5)
    h["qform_code"], h["vox_offset"] = 1, 352
    h["scl_slope"], h["scl_inter"] = slope, 0.0
    raw = h.binaryblock + bytes(4) + data.tobytes(order="F")
    path.write_bytes(gzip.compress(raw, 6, mtime=0) if path.suffix == ".gz" else raw)


def _rows(rec, native, path: Path, sel, what: str, tag: str, kw: dict) -> None:
    def py():
        return python_read(path, Selector(index=sel or ()), None)

    rec.add(f"python {what}", tag, bench(py, **kw))
    if native is None:
        return
    got, _ = native.read_nifti(str(path), sel)
    want = py().kspace.numpy()
    assert got.tobytes(order="F") == np.asfortranarray(want).tobytes(order="F")
    rec.add(f"native {what}", tag, bench(lambda: native.read_nifti(str(path), sel), **kw))
    out = np.empty(got.shape, got.dtype, order="F")
    into = bench(lambda: native.read_nifti_into(str(path), out, sel), **kw)
    rec.add(f"native_into {what}", tag, into)


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    native = load_native()
    rec = Recorder("nifti_read", device)
    kw = {"warmup": args.warmup, "reps": args.reps, "on_cuda": False}
    tmp = Path(tempfile.mkdtemp(prefix="nifti_read_"))
    try:
        for dtype, slope in ((np.int16, 0.5), (np.float32, 1.0)):
            data = _volume(dtype)
            for suffix in (".nii.gz", ".nii"):
                path = tmp / f"vol_{np.dtype(dtype).name}{suffix}"
                _write(path, data, slope)
                tag = f"{np.dtype(dtype).name}{suffix} {path.stat().st_size >> 10}KiB"
                for sel, what in ((None, "full"), (SLICE, "slice")):
                    _rows(rec, native, path, sel, f"{what}", tag, kw)
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
