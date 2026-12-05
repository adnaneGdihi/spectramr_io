"""Synthetic DICOM series and Enhanced MR files with known geometry, and the per-voxel oracle.

The oracle is PS3.3 C.7.6.2.1.1 applied to each source file on its own: pixel (i, j) of a slice
sits at IPP + i * col_cos * PixelSpacing[0] + j * row_cos * PixelSpacing[1]. A returned slice is
matched to its source by its (unique) pixels, so the check holds whatever order or sign
convention a reader picks, and depends on no other reader.
"""

from pathlib import Path

import numpy as np
from _dicom_oracle import ds, pydicom, rotation, write
from pydicom.datadict import tag_for_keyword
from pydicom.dataset import Dataset

ENHANCED_MR = "1.2.840.10008.5.1.4.1.1.4.1"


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
