"""``read_nifti`` selectors against nibabel's ``dataobj[sel]``, bit for bit.

A selector is NumPy basic indexing of the on-disk axes: ints, slices (any step) and Ellipsis in
any position. The oracle is ``nib.load(p).dataobj[sel]`` (float64 once scaled), compared at the
same dtype: unscaled data at its stored dtype, scaled data with ``dtype="float64"`` and, for the
float32 read, ``get_fdata(dtype=np.float32)[sel]``. Standalone of the Python reader: run with
``pytest --noconftest``.
"""

import nibabel as nib
import numpy as np
import pytest
from test_nifti import _data, write

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

SHAPES = [(6, 5), (5, 6, 7), (4, 5, 3, 3), (3, 4, 2, 3, 2)]
DTYPES = [np.uint8, np.int16, np.int32, np.uint32, np.float32, np.float64]
# (slope, inter): None is unscaled. Negative slope with inter 0 and slope 1 with inter != 0 are the
# two shapes where nibabel skips an arithmetic step.
SCALINGS = [None, (0.37, -12.5), (-2.0, 0.0), (1.0, 5.5)]


def selectors(shape):
    n, last = len(shape), shape[-1]
    return [
        None,
        (),
        Ellipsis,
        (Ellipsis, 0),
        (Ellipsis, -1),
        (Ellipsis, np.int64(1)),
        (Ellipsis, slice(1, last)),
        (Ellipsis, slice(None, None, 2)),
        (Ellipsis, slice(last - 1, 0, -2)),
        (Ellipsis, slice(2, 2)),
        (slice(None, None, 2),),
        (slice(None, None, -1),),
        (slice(-100, 100, 3),),
        (0,),
        1,
        (-1, Ellipsis),
        (slice(1, -1), Ellipsis, 0),
        (0, Ellipsis, slice(None, None, -1)),
        (slice(None, None, -2),) + (slice(None),) * (n - 2) + (-1,),
        (0,) * n,
        (-1,) * n,
        (slice(None),) * (n - 1) + (slice(None, None, 2),),
        (Ellipsis, 1, slice(None, None, 2)),
    ]


def pairs(dtype, scaling, shape, version, gz, tmp_path, be=False):
    slope, inter = scaling or (1.0, 0.0)
    data = _data(shape, dtype, seed=len(shape))
    data.flat[::7] = 0
    if np.dtype(dtype).kind == "f":
        data.flat[3] = -0.0
    p = write(
        tmp_path / f"v.nii{'.gz' if gz else ''}",
        data,
        slope=slope,
        inter=inter,
        version=version,
        gz=gz,
        be=be,
    )
    return p, nib.load(str(p), mmap=False)


def same(got, want):
    assert got.dtype == want.dtype.newbyteorder("="), (got.dtype, want.dtype)
    assert got.shape == want.shape
    assert np.ascontiguousarray(got).tobytes() == np.ascontiguousarray(want).tobytes()


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scaling", SCALINGS, ids=str)
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("gz", [None, "zlib"])
def test_selection_equals_nibabel(tmp_path, shape, dtype, scaling, version, gz):
    p, img = pairs(dtype, scaling, shape, version, gz, tmp_path)
    fdata32 = np.asarray(img.get_fdata(dtype=np.float32))
    for sel in selectors(shape):
        want = np.asarray(img.dataobj[sel] if sel is not None else img.dataobj[...])
        if scaling is None:
            got, _ = native.read_nifti(str(p), sel)
            same(got, want)
        else:
            got, _ = native.read_nifti(str(p), sel, dtype="float64")
            same(got, want)
            got, _ = native.read_nifti(str(p), sel, dtype="float32")
            same(got, fdata32[sel if sel is not None else ...])


@pytest.mark.parametrize("gz", [None, "zlib"])
@pytest.mark.parametrize("be", [False, True])
def test_selection_into_and_buffer_equal_nibabel(tmp_path, gz, be):
    p, img = pairs(np.int16, (0.37, -12.5), (5, 6, 7), 1, gz, tmp_path, be=be)
    raw = p.read_bytes()
    for sel in selectors((5, 6, 7)):
        want = np.asarray(img.dataobj[sel if sel is not None else ...])
        for src in (str(p), raw):
            got, _ = native.read_nifti(src, sel, dtype="float64")
            same(got, want)
        out = np.empty(want.shape, np.float64, order="F")
        native.read_nifti_into(str(p), out, sel, dtype="float64")
        same(out, want)


def test_a_selection_equal_to_the_whole_volume_is_the_whole_volume(tmp_path):
    p, img = pairs(np.int16, None, (5, 6, 7), 1, "zlib", tmp_path)
    for sel in [
        (slice(None),) * 3,
        (Ellipsis,),
        (slice(0, 5), slice(0, 6)),
        (slice(None), Ellipsis),
    ]:
        got, _ = native.read_nifti(str(p), sel)
        same(got, np.asarray(img.dataobj[sel]))


@pytest.mark.parametrize("gz", [None, "zlib"])
def test_out_of_range_and_malformed_selectors_raise(tmp_path, gz):
    p, img = pairs(np.int16, None, (4, 5, 6), 1, gz, tmp_path)
    # nibabel raises ValueError for a too-large int and accepts a too-small negative one, so only
    # too many indices is compared with it; the reader raises IndexError as NumPy does.
    with pytest.raises(IndexError):
        img.dataobj[(0, 0, 0, 0)]
    for sel in [(4,), (0, -6), (Ellipsis, 6), (Ellipsis, -7), (0, 0, 0, 0), (Ellipsis, Ellipsis)]:
        with pytest.raises(IndexError):
            native.read_nifti(str(p), sel)
    for sel in [(slice(None), 1.5), (Ellipsis, True), (None, 0), [0, 1], (np.array([0, 1]),), "a"]:
        with pytest.raises(ValueError, match="selector"):
            native.read_nifti(str(p), sel)
    with pytest.raises(ValueError, match="zero"):
        native.read_nifti(str(p), (slice(None, None, 0),))
