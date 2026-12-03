"""Shared oracle for the Rust DICOM reader tests: pydicom writers and the bit-exact comparison

Every test writes a synthetic file or series with pydicom and asserts the native array, its dtype
and every facade attr (`spectramr.data.readers.dicom`) are bit-for-bit the facade's.
"""

from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
pydicom = pytest.importorskip("pydicom")

from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.encaps import encapsulate  # noqa: E402
from pydicom.pixels import apply_rescale  # noqa: E402, F401 (re-exported to the tests)
from pydicom.uid import (  # noqa: E402
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,  # noqa: F401 (re-exported)
    JPEGBaseline8Bit,
    generate_uid,
)
from pydicom.valuerep import DSfloat  # noqa: E402
from spectramr.data.readers.dicom import read_dicom as facade_read  # noqa: E402
from spectramr.data.readers.registry import Selector  # noqa: E402

SERIES_UID = generate_uid()


def ds(v: float) -> DSfloat:
    return DSfloat(float(v), auto_format=True)


def write(path, pixels, *, ts=ExplicitVRLittleEndian, bits_stored=None, instance=None, **tags):
    """One Part 10 file; `pixels` (rows, cols) or (frames, rows, cols) in its stored dtype."""
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ts
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    d = Dataset()
    d.file_meta = meta
    d.SeriesInstanceUID = SERIES_UID
    d.Rows, d.Columns = pixels.shape[-2:]
    if pixels.ndim == 3:
        d.NumberOfFrames = pixels.shape[0]
    d.BitsAllocated = pixels.dtype.itemsize * 8
    d.BitsStored = bits_stored or d.BitsAllocated
    d.HighBit = d.BitsStored - 1
    d.PixelRepresentation = int(pixels.dtype.kind == "i")
    d.SamplesPerPixel = 1
    d.PhotometricInterpretation = "MONOCHROME2"
    if instance is not None:
        d.InstanceNumber = instance
    for k, v in tags.items():
        setattr(d, k, v)
    if ts == JPEGBaseline8Bit:
        d.PixelData = encapsulate([b"\xff\xd8\xff\xd9"])
    else:
        order = ">" if ts == ExplicitVRBigEndian else "<"
        d.PixelData = pixels.astype(pixels.dtype.newbyteorder(order)).tobytes()
    d.save_as(path, enforce_file_format=True)
    return path


def rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q


def write_series(
    folder: Path, n=8, shape=(12, 10), dtype=np.int16, seed=0, oblique=False, per_slice=None, **tags
):
    """A series whose file names are not in InstanceNumber order; IPP steps along the normal."""
    folder.mkdir()
    r = np.random.default_rng(seed)
    rot = rotation(seed) if oblique else np.eye(3)
    row, col = rot[0], rot[1]
    normal = np.cross(row, col)
    info = np.iinfo(dtype)
    order = r.permutation(n)
    for k in range(n):
        px = r.integers(max(info.min, -3000), min(info.max, 4000), shape, endpoint=True)
        extra = dict(tags)
        if per_slice:
            extra.update(per_slice(k))
        write(
            folder / f"img_{order[k]:03d}.dcm",
            px.astype(dtype),
            instance=k + 1,
            ImageOrientationPatient=[ds(v) for v in (*row, *col)],
            ImagePositionPatient=[ds(v) for v in np.array([-120.5, 33.25, 7.0]) + 2.5 * k * normal],
            PixelSpacing=[ds(0.9375), ds(0.8)],
            **extra,
        )
    return folder


def native_read(path, index=()):
    return native.read_dicom(str(path), tuple(index))


def facade(path, index=()):
    rec = facade_read(Path(path), Selector(index=tuple(index)), None)
    return rec.kspace.numpy(), dict(rec.attrs)


def bits(a: np.ndarray) -> bytes:
    a = np.ascontiguousarray(a)
    return a.astype(a.dtype.newbyteorder("=")).tobytes()


def assert_same(arr, attrs, ref_arr, ref_attrs):
    """Bit-exact equality of the array, its dtype and every facade attr."""
    assert arr.dtype == ref_arr.dtype.newbyteorder("="), f"dtype {arr.dtype} vs {ref_arr.dtype}"
    assert arr.shape == ref_arr.shape, f"shape {arr.shape} vs {ref_arr.shape}"
    assert bits(arr) == bits(ref_arr), "array values differ"
    assert set(attrs) == set(ref_attrs), f"keys {sorted(attrs)} vs {sorted(ref_attrs)}"
    a, b = attrs["affine"], ref_attrs["affine"]
    assert (a is None) == (b is None), f"affine {a} vs {b}"
    if a is not None:
        assert a.dtype == b.dtype == np.float64 and bits(a) == bits(b), f"affine\n{a}\nvs\n{b}"
    for k in sorted(set(attrs) - {"affine"}):
        assert attrs[k] == ref_attrs[k], f"{k}: {attrs[k]!r} vs {ref_attrs[k]!r}"
        assert type(attrs[k]) is type(ref_attrs[k]) or k == "disk_dtype", k


def check(path, index=()):
    arr, attrs = native_read(path, index)
    assert_same(arr, attrs, *facade(path, index))
    return arr, attrs
