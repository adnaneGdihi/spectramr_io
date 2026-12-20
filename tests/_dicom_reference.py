"""The library reader the Rust DICOM reader is compared against: pydicom alone, no spectraMR.

Ported from the retired ``spectramr.data.readers.dicom`` so the comparison no longer needs a
spectraMR tree that still carries it. A directory is a series ordered by InstanceNumber; samples
pass through ``apply_rescale``; the affine is built from the first file in that order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")
from pydicom.pixels import apply_rescale

_PREAMBLE = 128


def _is_dicom_file(path: Path) -> bool:
    if not path.is_file():
        return False
    with open(path, "rb") as fh:
        fh.seek(_PREAMBLE)
        return fh.read(4) == b"DICM"


def _series_headers(directory: Path) -> list[tuple[Path, Any]]:
    files = [f for f in sorted(directory.iterdir()) if _is_dicom_file(f)]
    if not files:
        raise ValueError(f"{directory} holds no DICOM file")
    headers = [(f, pydicom.dcmread(str(f), stop_before_pixels=True)) for f in files]
    numbers = [getattr(h, "InstanceNumber", None) for _, h in headers]
    if None in numbers:
        missing = [f.name for (f, _), n in zip(headers, numbers, strict=True) if n is None]
        raise ValueError(
            f"{directory}: InstanceNumber missing on {missing}; cannot order the series"
        )
    if len(set(map(int, numbers))) != len(numbers):
        raise ValueError(f"{directory}: duplicate InstanceNumber; the folder mixes series")
    return sorted(headers, key=lambda fh: int(fh[1].InstanceNumber))


def _geometry(ds: Any, slice_spacing: float | None):
    """Affine (LPS; index order row, column, slice) and spacing; nothing is defaulted."""
    if not all(
        hasattr(ds, k) for k in ("ImageOrientationPatient", "ImagePositionPatient", "PixelSpacing")
    ):
        return None, None
    row_cos, col_cos = np.asarray(ds.ImageOrientationPatient, dtype=np.float64).reshape(2, 3)
    d_row, d_col = (float(v) for v in ds.PixelSpacing)
    if slice_spacing is None and hasattr(ds, "SliceThickness"):
        slice_spacing = float(ds.SliceThickness)
    if slice_spacing is None:
        return None, (d_row, d_col, None)
    affine = np.eye(4)
    # Moving down a row steps along the column cosine, and across a column along the row cosine.
    affine[:3, 0] = col_cos * d_row
    affine[:3, 1] = row_cos * d_col
    affine[:3, 2] = np.cross(row_cos, col_cos) * slice_spacing
    affine[:3, 3] = np.asarray(ds.ImagePositionPatient, dtype=np.float64)
    return affine, (d_row, d_col, slice_spacing)


def _read_series(directory: Path, index: tuple):
    if Ellipsis in index:
        raise ValueError(
            "a DICOM series selector indexes (slice, row, col) explicitly; no Ellipsis"
        )
    headers = _series_headers(directory)
    first, rest = (index[0], index[1:]) if index else (slice(None), ())
    single = isinstance(first, (int, np.integer))
    picked = [headers[first]] if single else headers[first]
    datasets = [pydicom.dcmread(str(f)) for f, _ in picked]
    pixels = [apply_rescale(ds.pixel_array, ds) for ds in datasets]
    array = pixels[0][rest] if single else np.stack(pixels)[(slice(None), *rest)]
    positions = [
        np.asarray(h.ImagePositionPatient, float)
        for _, h in headers[:2]
        if hasattr(h, "ImagePositionPatient")
    ]
    spacing = float(np.linalg.norm(positions[1] - positions[0])) if len(positions) == 2 else None
    return array, datasets[0], len(headers), spacing


def library_read(path: Path, index: tuple = ()) -> tuple[np.ndarray, dict]:
    """``(array, attrs)`` as the retired library reader returned them (array native-endian)."""
    path = Path(path)
    if path.is_dir():
        array, ref, n_slices, spacing = _read_series(path, index)
    else:
        ref = pydicom.dcmread(str(path))
        array = apply_rescale(ref.pixel_array, ref)[index]
        n_slices, spacing = 1, None
    affine, voxel = _geometry(ref, spacing)
    slope = float(getattr(ref, "RescaleSlope", 1.0))
    inter = float(getattr(ref, "RescaleIntercept", 0.0))
    attrs = {
        "source_format": "dicom",
        "shape_on_disk": (n_slices, int(ref.Rows), int(ref.Columns))
        if path.is_dir()
        else tuple(ref.pixel_array.shape),
        "disk_dtype": np.dtype(ref.pixel_array.dtype),
        "affine": affine,
        "spacing": voxel,
        "scl_slope": slope,
        "scl_inter": inter,
        "scaling_applied": (slope, inter) != (1.0, 0.0),
        "series_instance_uid": str(getattr(ref, "SeriesInstanceUID", "")),
    }
    array = np.asarray(array)
    if not array.dtype.isnative:
        array = array.astype(array.dtype.newbyteorder("="))
    return array, attrs
