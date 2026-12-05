"""Freeze the retired pydicom ``DicomStrategy`` output into ``dicom_strategy.npz``.

Run from the repository root (the Python reader must still exist):
    PYTHONPATH=src python native/tests/goldens/make_dicom_golden.py

Variants ``single`` / ``double`` are ``DicomStrategy().load(...)["data"]`` under that
``data.precision.mode``. An output case ``<series>@<k>`` is the load with
``metadata={"slice_index": k}``. Every series here has InstanceNumber ascending along the slice
normal, so the old InstanceNumber order and the Rust slice-normal order agree; where they do
not is an open owner decision, not frozen here.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ["SPECTRAMR_READER_BACKEND"] = "python"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pydicom
from _golden import save
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from pydicom.valuerep import DSfloat
from spectramr.data.io_strategies import DicomStrategy, native_reader_selected
from spectramr.data.precision import PrecisionPlan, configure_precision

SHAPE = (13, 11)


def ds(v: float) -> DSfloat:
    return DSfloat(float(v), auto_format=True)


def write(path: Path, px: np.ndarray, series_uid: str, instance: int | None = None, **tags) -> None:
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    d = Dataset()
    d.file_meta = meta
    d.SeriesInstanceUID = series_uid
    d.Rows, d.Columns = px.shape
    d.BitsAllocated = d.BitsStored = px.dtype.itemsize * 8
    d.HighBit = d.BitsStored - 1
    d.PixelRepresentation = int(px.dtype.kind == "i")
    d.SamplesPerPixel = 1
    d.PhotometricInterpretation = "MONOCHROME2"
    if instance is not None:
        d.InstanceNumber = instance
    for k, v in tags.items():
        setattr(d, k, v)
    d.PixelData = px.astype(px.dtype.newbyteorder("<")).tobytes()
    d.save_as(path, enforce_file_format=True)


def pixels(rng: np.random.Generator, dtype, lo: int, hi: int) -> np.ndarray:
    return rng.integers(lo, hi, SHAPE, endpoint=True).astype(dtype)


def file_cases(rng: np.random.Generator) -> dict[str, tuple[np.ndarray, dict]]:
    i16 = pixels(rng, np.int16, -2000, 3000)
    return {
        "none": (i16, {}),
        "slope2": (i16, {"RescaleSlope": ds(2)}),
        "slope_frac": (i16, {"RescaleSlope": ds(0.37)}),
        "inter": (i16, {"RescaleIntercept": ds(-1024)}),
        "inter_frac": (i16, {"RescaleIntercept": ds(-0.3)}),
        "both_exact": (i16, {"RescaleSlope": ds(2), "RescaleIntercept": ds(-1024)}),
        "both_frac": (i16, {"RescaleSlope": ds(0.1), "RescaleIntercept": ds(-0.3)}),
        "identity": (i16, {"RescaleSlope": ds(1), "RescaleIntercept": ds(0)}),
        "slope_zero": (i16, {"RescaleSlope": ds(0), "RescaleIntercept": ds(5)}),
        "int32_big": (pixels(rng, np.int32, -(2**30), 2**30), {}),
        "int32_big_frac": (
            pixels(rng, np.int32, -(2**30), 2**30),
            {"RescaleSlope": ds(0.5), "RescaleIntercept": ds(0.25)},
        ),
        "uint32_big": (pixels(rng, np.uint32, 2**24, 2**32 - 1), {"RescaleSlope": ds(3)}),
        "uint16_frac": (
            pixels(rng, np.uint16, 0, 65535),
            {"RescaleSlope": ds(1.5), "RescaleIntercept": ds(-7)},
        ),
        "uint8": (pixels(rng, np.uint8, 0, 255), {}),
        "uint8_slope": (pixels(rng, np.uint8, 0, 255), {"RescaleSlope": ds(0.01)}),
    }


def write_series(folder: Path, rng, n: int, per_slice) -> None:
    folder.mkdir()
    uid = generate_uid()
    order = rng.permutation(n)  # file names out of InstanceNumber order
    for k in range(n):
        write(
            folder / f"img_{order[k]:03d}.dcm",
            pixels(rng, np.int16, -3000, 4000),
            uid,
            instance=k + 1,
            ImageOrientationPatient=[ds(v) for v in (1, 0, 0, 0, 1, 0)],
            ImagePositionPatient=[ds(-120.5), ds(33.25), ds(7.0 + 2.5 * k)],
            PixelSpacing=[ds(0.9375), ds(0.8)],
            **per_slice(k),
        )


def series_cases() -> dict[str, tuple[int, object, list[int]]]:
    """name -> (slices, per-slice tags, slice indices also frozen)."""
    return {
        "series_per_slice": (
            4,
            lambda k: {"RescaleSlope": ds(0.1 * (k + 1)), "RescaleIntercept": ds(-k)},
            [0, 2],
        ),
        "series_lone_slope": (3, lambda k: {"RescaleSlope": ds(2.5)}, [1]),
        "series_lone_inter": (3, lambda k: {"RescaleIntercept": ds(-0.7)}, []),
        "series_plain": (3, lambda k: {}, [2]),
    }


def main() -> None:
    assert not native_reader_selected(), "the golden is the Python reader's"
    rng = np.random.default_rng(20261204)
    files: dict[str, dict[str, bytes]] = {}
    outs: dict[str, dict[str, np.ndarray]] = {"single": {}, "double": {}}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        loads: list[tuple[str, Path, dict | None]] = []
        for case, (px, tags) in file_cases(rng).items():
            path = root / f"{case}.dcm"
            write(path, px, generate_uid(), **tags)
            files[case] = {path.name: path.read_bytes()}
            loads.append((case, path, None))
        for case, (n, per_slice, picks) in series_cases().items():
            folder = root / case
            write_series(folder, rng, n, per_slice)
            files[case] = {f.name: f.read_bytes() for f in sorted(folder.iterdir())}
            loads.append((case, folder, None))
            loads += [(f"{case}@{k}", folder, {"slice_index": k}) for k in picks]
        for mode in outs:
            configure_precision(PrecisionPlan(mode))
            for case, path, metadata in loads:
                outs[mode][case] = DicomStrategy().load(str(path), metadata)["data"].numpy()
    configure_precision(PrecisionPlan())
    versions = f"numpy={np.__version__} pydicom={pydicom.__version__}"
    print(save("dicom_strategy", files, outs, versions))


if __name__ == "__main__":
    main()
