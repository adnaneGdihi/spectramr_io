"""Freeze the retired h5py / scipy ``MatStrategy`` output into ``mat_strategy.npz``.

Run from the repository root (the Python reader must still exist):
    PYTHONPATH=src python native/tests/goldens/make_mat_golden.py

Variant ``header`` is ``MatStrategy().load(path, {"mat_key": key})["data"]`` under
``data.precision.mode="header"`` (dtypes as stored; the single/double downcast is shared Python
code, not the reader's). Output cases are ``<file>@<key>``. v7.3 files are h5py files with a
MATLAB userblock, written as MATLAB writes them: the HDF5 dataset is the MATLAB array transposed.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ["SPECTRAMR_READER_BACKEND"] = "python"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import numpy as np
import scipy
import scipy.io
from _golden import save
from spectramr.data.io_strategies import MatStrategy, native_reader_selected
from spectramr.data.precision import PrecisionPlan, configure_precision

HEAD = b"MATLAB 7.3 MAT-file, Platform: GLNXA64, synthetic".ljust(116) + b"\0" * 8 + b"\x00\x01IM"
CLASS = {
    "float64": "double",
    "float32": "single",
    "int16": "int16",
    "uint16": "uint16",
    "int32": "int32",
    "uint8": "uint8",
    "int64": "int64",
}


def real(rng, shape, dtype):
    if np.dtype(dtype).kind == "f":
        return rng.normal(size=shape).astype(dtype)
    info = np.iinfo(dtype)
    return rng.integers(max(info.min, -(2**40)), min(info.max, 2**40), shape).astype(dtype)


def cplx(rng, shape, part):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(
        np.complex64 if part == "float32" else np.complex128
    )


def special() -> np.ndarray:
    """MATLAB (2, 4) complex double with the values `real + 1j * imag` does not copy."""
    inf, nan = np.inf, np.nan
    re = np.array([[0.0, -0.0, 1.5, -0.0], [inf, -inf, nan, 2.0]])
    im = np.array([[-0.0, 0.0, inf, -inf], [1.0, -0.0, 3.0, nan]])
    z = np.empty(re.shape, np.complex128)
    z.real, z.imag = re, im
    return z


def write_v73(path: Path, mats: dict[str, tuple[np.ndarray, str]]) -> None:
    """`mats`: name (``a/b`` for a struct field) -> (MATLAB-shaped array, MATLAB class)."""
    with h5py.File(path, "w", userblock_size=512) as f:
        for name, (arr, cls) in mats.items():
            if np.iscomplexobj(arr):
                ct = np.dtype([("real", arr.real.dtype), ("imag", arr.real.dtype)])
                data = np.zeros(arr.T.shape, ct)
                data["real"], data["imag"] = arr.T.real, arr.T.imag
            else:
                data = np.asarray(arr).T
            d = f.create_dataset(name, data=data)
            if "/" not in name:
                d.attrs["MATLAB_class"] = np.bytes_(cls)
    raw = bytearray(path.read_bytes())
    raw[: len(HEAD)] = HEAD
    path.write_bytes(bytes(raw))


def v73_vars(rng) -> dict[str, tuple[np.ndarray, str]]:
    out: dict[str, tuple[np.ndarray, str]] = {}
    for nd, shape in enumerate([(5,), (3, 4), (2, 3, 4), (2, 3, 2, 5)], start=1):
        out[f"r{nd}_f64"] = (real(rng, shape, "float64"), "double")
        out[f"r{nd}_f32"] = (real(rng, shape, "float32"), "single")
        out[f"c{nd}_c64"] = (cplx(rng, shape, "float32"), "single")
        out[f"c{nd}_c128"] = (cplx(rng, shape, "float64"), "double")
    for dtype in ("int16", "uint16", "int32", "uint8", "int64"):
        out[f"i_{dtype}"] = (real(rng, (4, 3, 2), dtype), CLASS[dtype])
    out["logical"] = ((rng.random((3, 5)) > 0.5).astype(np.uint8), "logical")
    out["special"] = (special(), "double")
    out["s/kb"] = (real(rng, (3, 4), "float64"), "double")
    return out


def main() -> None:
    assert not native_reader_selected(), "the golden is the Python reader's"
    rng = np.random.default_rng(20261204)
    configure_precision(PrecisionPlan("header"))
    files: dict[str, dict[str, bytes]] = {}
    outs: dict[str, dict[str, np.ndarray]] = {"header": {}}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        v73 = root / "v73.mat"
        mats = v73_vars(rng)
        write_v73(v73, mats)
        v5 = root / "v5.mat"
        v5_vars = {"x": real(rng, (3, 4, 2), "float64"), "z": cplx(rng, (3, 4), "float64")}
        scipy.io.savemat(v5, v5_vars, do_compression=True)
        for path, keys in ((v73, list(mats)), (v5, list(v5_vars))):
            files[path.stem] = {path.name: path.read_bytes()}
            for key in keys:
                data = MatStrategy().load(str(path), {"mat_key": key.replace("/", ".")})["data"]
                outs["header"][f"{path.stem}@{key.replace('/', '.')}"] = data.numpy()
    configure_precision(PrecisionPlan())
    versions = f"numpy={np.__version__} h5py={h5py.__version__} scipy={scipy.__version__}"
    print(save("mat_strategy", files, outs, versions))


if __name__ == "__main__":
    main()
