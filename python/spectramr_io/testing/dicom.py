"""Writes synthetic DICOM Part 10 files for the tests of the DICOM readers, here and in spectraMR.

``write`` stores one file (a slice or a legacy multi-frame stack) in a chosen transfer syntax;
``write_series`` and ``stack`` store a series whose file names are not in InstanceNumber order and
whose IPP steps along the slice normal; ``enhanced`` stores an Enhanced MR file with per-frame
positions. Every call needs pydicom and raises ``ImportError`` naming it when it is absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import pydicom
    from pydicom.datadict import tag_for_keyword
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.encaps import encapsulate
    from pydicom.uid import generate_uid
    from pydicom.valuerep import DSfloat

    HAVE_PYDICOM = True
except ImportError:
    pydicom = None
    HAVE_PYDICOM = False

# The UIDs as plain strings, so the signatures below need no pydicom at import.
EXPLICIT_VR_LITTLE_ENDIAN = "1.2.840.10008.1.2.1"
EXPLICIT_VR_BIG_ENDIAN = "1.2.840.10008.1.2.2"
JPEG_BASELINE_8BIT = "1.2.840.10008.1.2.4.50"
MR_IMAGE = "1.2.840.10008.5.1.4.1.1.4"
ENHANCED_MR = "1.2.840.10008.5.1.4.1.1.4.1"

_SERIES_UID: list[str] = []


def _require() -> None:
    if not HAVE_PYDICOM:
        raise ImportError("spectramr_io.testing.dicom needs pydicom to write DICOM files")


def _series_uid() -> str:
    # One SeriesInstanceUID per process, as every file these writers make belongs to one series.
    if not _SERIES_UID:
        _SERIES_UID.append(generate_uid())
    return _SERIES_UID[0]


def ds(v: float) -> Any:
    """A DS value that prints `v` exactly (pydicom's `DSfloat(auto_format=True)`)."""
    _require()
    return DSfloat(float(v), auto_format=True)


def write(
    path,
    pixels,
    *,
    ts=EXPLICIT_VR_LITTLE_ENDIAN,
    bits_stored=None,
    instance=None,
    encoded=None,
    fragments=1,
    offset_table=True,
    **tags,
):
    """One Part 10 file; `pixels` (rows, cols) or (frames, rows, cols) in its stored dtype.

    A compressed `ts` takes `encoded`, the coded stream of each frame, stored in `fragments` items
    per frame with or without a Basic Offset Table.
    """
    _require()
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ts
    meta.MediaStorageSOPClassUID = MR_IMAGE
    meta.MediaStorageSOPInstanceUID = generate_uid()
    d = Dataset()
    d.file_meta = meta
    d.SeriesInstanceUID = _series_uid()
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
    if encoded is not None:
        d.PixelData = encapsulate(encoded, fragments_per_frame=fragments, has_bot=offset_table)
    elif ts == JPEG_BASELINE_8BIT:
        d.PixelData = encapsulate([b"\xff\xd8\xff\xd9"])
    else:
        order = ">" if ts == EXPLICIT_VR_BIG_ENDIAN else "<"
        d.PixelData = pixels.astype(pixels.dtype.newbyteorder(order)).tobytes()
    d.save_as(path, enforce_file_format=True)
    return path


def rotation(seed):
    """A random 3x3 orthonormal matrix; rows 0 and 1 are the row and column cosines."""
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


def stack(
    folder: Path,
    n=6,
    *,
    shape=(9, 7),
    seed=0,
    oblique=True,
    step=2.5,
    instances=None,
    spacing=(0.9375, 0.8),
    per_file=None,
    **tags,
):
    """`n` files at `origin + k * step * normal`; InstanceNumber `instances[k]`, file names shuffled."""
    folder.mkdir()
    r = np.random.default_rng(seed)
    rot = rotation(seed) if oblique else np.eye(3)
    row, col = rot[0], rot[1]
    normal = np.cross(row, col)
    instances = list(range(1, n + 1)) if instances is None else instances
    names = r.permutation(n)
    for k in range(n):
        extra = dict(tags)
        if per_file:
            extra.update(per_file(k))
        pos = extra.pop("_pos", np.array([-120.5, 33.25, 7.0]) + step * k * normal)
        geo = {
            "ImageOrientationPatient": [ds(v) for v in (*row, *col)],
            "ImagePositionPatient": [ds(v) for v in pos],
            "PixelSpacing": [ds(v) for v in spacing],
        }
        px = r.integers(-3000, 4000, shape).astype(np.int16)
        write(folder / f"f{names[k]:03d}.dcm", px, instance=instances[k], **{**geo, **extra})
    return folder


def _seq(**kw):
    d = Dataset()
    for k, v in kw.items():
        setattr(d, k, v)
    return [d]


def enhanced(
    path: Path,
    n=5,
    *,
    shape=(8, 6),
    seed=4,
    order=None,
    shared_rescale=None,
    frame_rescale=None,
    both_groups=False,
):
    """An Enhanced MR file whose frame `k` sits at slice `order[k]` of an oblique stack.

    Orientation and pixel measures are shared; position is per frame. Rescale is shared
    (`shared_rescale`), per frame (`frame_rescale(k)`), or in both groups (`both_groups`, invalid).
    """
    _require()
    r = np.random.default_rng(seed)
    rot = rotation(seed)
    row, col = rot[0], rot[1]
    normal = np.cross(row, col)
    order = list(range(n)) if order is None else order
    px = r.integers(0, 4000, (n, *shape)).astype(np.uint16)
    shared = Dataset()
    shared.PixelMeasuresSequence = _seq(PixelSpacing=[ds(0.7), ds(1.1)], SliceThickness=ds(2))
    shared.PlaneOrientationSequence = _seq(ImageOrientationPatient=[ds(v) for v in (*row, *col)])
    if shared_rescale or both_groups:
        s, i = shared_rescale or (2.0, 1.0)
        shared.PixelValueTransformationSequence = _seq(
            RescaleSlope=ds(s), RescaleIntercept=ds(i), RescaleType="US"
        )
    frames = []
    for k in range(n):
        f = Dataset()
        pos = np.array([10.0, -20.0, 30.0]) + 3.0 * order[k] * normal
        f.PlanePositionSequence = _seq(ImagePositionPatient=[ds(v) for v in pos])
        f.FrameContentSequence = _seq(
            StackID="1", InStackPositionNumber=order[k] + 1, DimensionIndexValues=[1, order[k] + 1]
        )
        if frame_rescale or both_groups:
            s, i = frame_rescale(k) if frame_rescale else (3.0, 0.0)
            f.PixelValueTransformationSequence = _seq(
                RescaleSlope=ds(s), RescaleIntercept=ds(i), RescaleType="US"
            )
        frames.append(f)
    dims = [
        _seq(
            DimensionIndexPointer=tag_for_keyword(k),
            FunctionalGroupPointer=tag_for_keyword("FrameContentSequence"),
        )[0]
        for k in ("StackID", "InStackPositionNumber")
    ]
    write(
        path,
        px,
        SOPClassUID=ENHANCED_MR,
        SharedFunctionalGroupsSequence=[shared],
        PerFrameFunctionalGroupsSequence=frames,
        DimensionIndexSequence=dims,
    )
    return path
