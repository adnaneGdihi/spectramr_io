"""Shared oracle for the Rust DICOM reader tests: the comparison and the per-voxel geometry check.

Every test writes a synthetic file or series with `spectramr_io.testing.dicom`. The native array
and dtype must be bit-for-bit the library reader's (`_dicom_reference`, pydicom alone) wherever its InstanceNumber
order agrees with the slice-normal order, as these series are written. The affine is NOT
compared with the library reader, which does no geometry ordering: it is checked per voxel
against each source file's own IPP (`check_world`, PS3.3 C.7.6.2.1.1): pixel (i, j) of a slice
sits at IPP + i * col_cos * PixelSpacing[0] + j * row_cos * PixelSpacing[1]. A returned slice is
matched to its source by its (unique) pixels, so the check holds whatever order or sign
convention a reader picks, and depends on no other reader.
"""

import io
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
pydicom = pytest.importorskip("pydicom")

from _dicom_reference import library_read
from pydicom.dataset import FileMetaDataset
from pydicom.pixels import apply_rescale  # noqa: F401 (re-exported to the tests)
from pydicom.uid import (  # noqa: F401 (re-exported to the tests)
    ExplicitVRBigEndian,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    JPEGBaseline8Bit,
)


def native_read(path, index=()):
    return native.read_dicom(str(path), tuple(index))


def facade(path, index=()):
    return library_read(Path(path), tuple(index))


def bits(a: np.ndarray) -> bytes:
    a = np.ascontiguousarray(a)
    return a.astype(a.dtype.newbyteorder("=")).tobytes()


EXTRA_KEYS = {"frame", "photometric", "acquisition"}


def assert_same(arr, attrs, ref_arr, ref_attrs, path, full=True):
    """Array and non-geometry attrs equal the library reader's; geometry equals the standard's.

    `full` reads (no selector) have their affine checked voxel by voxel against the sources."""
    assert arr.dtype == ref_arr.dtype.newbyteorder("="), f"dtype {arr.dtype} vs {ref_arr.dtype}"
    assert arr.shape == ref_arr.shape, f"shape {arr.shape} vs {ref_arr.shape}"
    assert bits(arr) == bits(ref_arr), "array values differ"
    assert set(attrs) == set(ref_attrs) | EXTRA_KEYS, f"keys {sorted(attrs)} vs {sorted(ref_attrs)}"
    assert attrs["frame"] == "LPS"
    a, b = attrs["affine"], ref_attrs["affine"]
    assert (a is None) == (b is None), f"affine {a} vs {b}"
    if a is not None:
        assert a.dtype == np.float64
        if full:
            check_world(arr, a, sources(Path(path)))
    s, t = attrs["spacing"], ref_attrs["spacing"]
    assert (s is None) == (t is None) and (s is None or s[:2] == t[:2]), f"spacing {s} vs {t}"
    if s is not None:
        assert (s[2] is None) == (t[2] is None) and (s[2] is None or abs(s[2] - t[2]) < 1e-9)
    skip = {"affine", "spacing"} | EXTRA_KEYS
    for k in sorted(set(ref_attrs) - skip):
        assert attrs[k] == ref_attrs[k], f"{k}: {attrs[k]!r} vs {ref_attrs[k]!r}"
        assert type(attrs[k]) is type(ref_attrs[k]) or k == "disk_dtype", k


def check(path, index=()):
    arr, attrs = native_read(path, index)
    assert_same(arr, attrs, *facade(path, index), path, full=not index)
    if index:  # the affine describes the on-disk volume, whatever the selection
        whole = native_read(path)[1]["affine"]
        assert (whole is None and attrs["affine"] is None) or bits(whole) == bits(attrs["affine"])
    return arr, attrs


def _bare(path, implicit):
    """The data set alone, as `dcmread(force=True)` reads a stream without preamble or meta."""
    buf = io.BytesIO()
    ds = pydicom.dcmread(path)
    # Without both, save_as still writes the preamble, DICM and meta group.
    ds.preamble = None
    ds.file_meta = FileMetaDataset()
    ds.save_as(buf, implicit_vr=implicit, little_endian=True, enforce_file_format=False)
    return buf.getvalue()


def _planes(path: Path):
    """(raw pixels, IPP, row cos, col cos, PixelSpacing, (slope, inter) | None) per frame of a file."""
    d = pydicom.dcmread(path)
    raw = d.pixel_array.reshape(-1, d.Rows, d.Columns)
    fg = d.get("PerFrameFunctionalGroupsSequence")
    out = []
    for k in range(raw.shape[0]):
        sources = [d] if fg is None else [fg[k], d.SharedFunctionalGroupsSequence[0]]

        def find(seq, attr, sources=sources):
            for s in sources:
                if seq is None and attr in s:
                    return s[attr].value
                if seq in s:
                    return s[seq][0][attr].value
            return None

        iop = np.array(
            find("PlaneOrientationSequence" if fg else None, "ImageOrientationPatient"), float
        )
        ipp = find("PlanePositionSequence" if fg else None, "ImagePositionPatient")
        ps = find("PixelMeasuresSequence" if fg else None, "PixelSpacing")
        tr = "PixelValueTransformationSequence" if fg else None
        slope, inter = find(tr, "RescaleSlope"), find(tr, "RescaleIntercept")
        # A lone tag rescales with the other at its identity, as the native reader applies it.
        resc = (
            None
            if slope is None and inter is None
            else (float(1 if slope is None else slope), float(0 if inter is None else inter))
        )
        out.append((raw[k], np.array(ipp, float), iop[:3], iop[3:], np.array(ps, float), resc))
    return out


def sources(path: Path):
    """Every frame of a file, or every file of a folder, as `_planes` tuples."""
    files = sorted(path.iterdir()) if path.is_dir() else [path]
    return [p for f in files for p in _planes(f)]


def expected_pixels(src):
    raw, *_, resc = src
    if resc is None:
        return raw
    # The rescale PS3.3 C.11.1.1.2 defines, in float64 with two roundings (no FMA).
    return raw.astype(np.float64) * resc[0] + resc[1]


def check_world(arr, affine, srcs, tol=1e-6):
    """Each returned slice equals one source bit for bit and the affine maps its voxels to that
    source's own IPP / orientation / spacing to `tol` mm. Returns the max error seen."""
    arr = arr.reshape(-1, *arr.shape[-2:])
    rows, cols = arr.shape[-2:]
    err = 0.0
    used = set()
    for k, sl in enumerate(arr):
        hits = [m for m, s in enumerate(srcs) if np.array_equal(s[0], sl) or _same(sl, s)]
        assert len(hits) == 1, f"slice {k} matches sources {hits}"
        m = hits[0]
        assert m not in used, f"source {m} returned twice"
        used.add(m)
        _, ipp, rc, cc, ps, _ = srcs[m]
        want = expected_pixels(srcs[m])
        want = want.astype(want.dtype.newbyteorder("="))
        assert sl.dtype == want.dtype, f"slice {k}: dtype {sl.dtype} vs {want.dtype}"
        assert sl.tobytes() == want.tobytes(), f"slice {k} pixels"
        for i, j in [(0, 0), (rows - 1, 0), (0, cols - 1), (rows - 1, cols - 1)]:
            truth = ipp + i * cc * ps[0] + j * rc * ps[1]
            got = (affine @ [i, j, k, 1.0])[:3]
            err = max(err, float(np.abs(got - truth).max()))
    assert err <= tol, f"affine misplaces voxels by {err} mm"
    return err


def _same(sl, src):
    want = expected_pixels(src)
    return sl.shape == want.shape and np.array_equal(np.asarray(sl, want.dtype), want)
