"""HDF5 k-space read, h5py (the loader's path) vs the native Rust reader.

Fixture: M4Raw-shaped k-space (18 slices, 4 coils, 256x256, complex64): the FFT of a smooth
phantom times smooth coil maps, plus complex noise, written in the three layouts the loader
meets: fastMRI-style contiguous, the released M4Raw column chunks (slices, coils, H, 1) under gzip
4, and the rechunked tree's one chunk per slice under gzip 1 + shuffle. Set SPECTRAMR_HDF5_FILE
(and SPECTRAMR_HDF5_KEY, default kspace) to time a real file instead.

Rows: `per-slice` reads every slice once in a shuffled order, as a DataLoader worker does over an
epoch (items/s = slices/s), through `h5_handle_cache.open_h5_dataset` + `ds[s]` (what
`io_strategies.read_h5_kspace` runs), h5py `read_direct` into a reused buffer, `native.read_hdf5`
and `native.read_hdf5_into`; `full` reads the volume. Every native row is checked bit for bit
against h5py first. Fixtures sit in the page cache (or tmpfs), so this times decode, not disk.
"""

import os
import shutil
import tempfile
from pathlib import Path

import h5py
import numpy as np
from _harness import Recorder, bench, load_native, parse_args, resolve_device
from spectramr.data.datasets.h5_handle_cache import close_all, open_h5_dataset

SHAPE = (18, 4, 256, 256)
LAYOUTS = {
    "contiguous": {},
    "released_col_gzip4": {"chunks": (18, 4, 256, 1), "compression": "gzip", "compression_opts": 4},
    "slice_gzip1_shuffle": {
        "chunks": (1, 4, 256, 256),
        "compression": "gzip",
        "compression_opts": 1,
        "shuffle": True,
    },
}


def _kspace() -> np.ndarray:
    rng = np.random.default_rng(0)
    s, _, h, w = SHAPE
    y, x = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    img = (np.exp(-(x**2 + y**2) * 4) + 0.5 * (x**2 + 0.6 * y**2 < 0.5)).astype(np.complex64)
    maps = np.stack(
        [
            np.exp(-((x - cx) ** 2 + (y - cy) ** 2))
            for cx, cy in ((-1, -1), (1, -1), (-1, 1), (1, 1))
        ]
    )
    vol = img[None, None] * maps[None] * np.linspace(0.5, 1.5, s)[:, None, None, None]
    k = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(vol, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )
    k = k + (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape)) * 2e-3
    return k.astype(np.complex64)


def _rows(rec, native, path: Path, key: str, tag: str, kw: dict) -> None:
    ds = open_h5_dataset(path, key)
    n = ds.shape[0]
    order = np.random.default_rng(1).permutation(n).tolist()
    buf = np.empty(ds.shape[1:], ds.dtype)

    def h5py_slices():
        for s in order:
            open_h5_dataset(path, key)[s]

    def h5py_direct():
        for s in order:
            open_h5_dataset(path, key).read_direct(buf, source_sel=np.s_[s])

    per = {**kw, "items": n}
    rec.add("h5py per-slice", tag, bench(h5py_slices, **per))
    rec.add("h5py_direct per-slice", tag, bench(h5py_direct, **per))
    rec.add("h5py full", tag, bench(lambda: open_h5_dataset(path, key)[()], **kw))
    if native is None:
        return
    p = str(path)
    for s in range(n):
        assert native.read_hdf5(p, key, s)[0].tobytes() == ds[s].tobytes(), f"slice {s} differs"
    assert native.read_hdf5(p, key)[0].tobytes() == ds[()].tobytes()

    def native_slices():
        for s in order:
            native.read_hdf5(p, key, s)

    def native_into():
        for s in order:
            native.read_hdf5_into(p, key, buf, s)

    rec.add("native per-slice", tag, bench(native_slices, **per))
    rec.add("native_into per-slice", tag, bench(native_into, **per))
    rec.add("native full", tag, bench(lambda: native.read_hdf5(p, key), **kw))


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    native = load_native()
    rec = Recorder("hdf5_read", device)
    kw = {"warmup": args.warmup, "reps": args.reps, "on_cuda": False}
    real = os.environ.get("SPECTRAMR_HDF5_FILE")
    if real:
        path = Path(real)
        _rows(rec, native, path, os.environ.get("SPECTRAMR_HDF5_KEY", "kspace"), path.name, kw)
        return
    tmp = Path(tempfile.mkdtemp(prefix="hdf5_read_"))
    try:
        data = _kspace()
        for name, layout in LAYOUTS.items():
            path = tmp / f"{name}.h5"
            with h5py.File(path, "w") as f:
                f.create_dataset("kspace", data=data, **layout)
            _rows(rec, native, path, "kspace", f"{name} {path.stat().st_size >> 20}MiB", kw)
    finally:
        close_all()
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
