"""GIPL reader vs SimpleITK 2.5 (ITK `GiplImageIO`) and the owner's `_affine`.

Files are written by SimpleITK where it can write them (uint8, int8, int16, uint16, float32,
float64; 2-D, 3-D; `.gipl` and `.gipl.gz`) and crafted byte for byte where it cannot (negative
`pixdim`, 4-D, a 2-D header, the 32-bit integer codes). GIPL stores no direction, only the sign
of each `pixdim`, and SimpleITK writes a 2-D image as a 3-D file with z = 1.

Pinned differences (see `core/gipl.rs`): a short body, an empty axis, a zero or non-finite
`pixdim` and a 4-D header with a zero z size raise here; ITK returns the short read, an empty
array, or nan. A gzip stream is recognised by its magic and not by the file name. A 4-D file
has `affine = None`.
"""

import gzip
import struct

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
sitk = pytest.importorskip("SimpleITK", reason="oracle: pip install SimpleITK into a private dir")

DTYPES = [np.uint8, np.int8, np.int16, np.uint16, np.float32, np.float64]
MAGIC = 4026526128
CODE = {
    np.dtype(np.uint8): 8,
    np.dtype(np.int8): 7,
    np.dtype(np.int16): 15,
    np.dtype(np.uint16): 16,
    np.dtype(np.float32): 64,
    np.dtype(np.float64): 65,
}


def owner_affine(img):
    """`spectramr.data.readers.simpleitk._affine`."""
    dim = img.GetDimension()
    direction = np.asarray(img.GetDirection(), dtype=np.float64).reshape(dim, dim)
    affine = np.eye(4)
    affine[:dim, :dim] = direction * np.asarray(img.GetSpacing(), dtype=np.float64)
    affine[:dim, 3] = img.GetOrigin()
    return affine


def header(dims=(4, 3, 2, 1), code=15, pix=(0.5, 0.7, 1.3, 1.0), origin=(0.0,) * 4, magic=MAGIC):
    b = struct.pack(">4HH4f", *dims, code, *pix) + b"x" * 80 + bytes(80) + bytes(2)
    b += struct.pack(">2d4d2f2fI", 0.0, 0.0, *origin, 0, 0, 0, 0, magic)
    assert len(b) == 256
    return b


def craft(path, dims, dtype, data=None, **kw):
    n = int(np.prod([max(d, 1) for d in dims]))
    data = np.arange(n).astype(dtype) if data is None else data
    path.write_bytes(
        header(dims, CODE[np.dtype(dtype)], **kw)
        + data.astype(np.dtype(dtype).newbyteorder(">")).tobytes()
    )
    return path


def sample(shape, dtype, seed=3):
    rng = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return rng.standard_normal(shape).astype(dtype) * 100
    info = np.iinfo(dtype)
    return rng.integers(info.min, int(info.max) + 1, shape, dtype=dtype, endpoint=False)


def same(got_f, want):
    """`got_f` is the reader's file-order Fortran array; `want` is SimpleITK's (z, y, x)."""
    got = np.asarray(got_f).T
    assert got.dtype == want.dtype and got.shape == want.shape
    assert np.ascontiguousarray(got).tobytes() == np.ascontiguousarray(want).tobytes()


def check(path, ndim=None):
    img = sitk.ReadImage(str(path))
    want = sitk.GetArrayFromImage(img)
    got, attrs = native.read_gipl(str(path))
    same(got, want)
    assert attrs["source_format"] == "gipl"
    assert attrs["spacing"] == tuple(abs(s) for s in img.GetSpacing())
    assert attrs["origin"] == tuple(img.GetOrigin())
    assert attrs["shape_on_disk"] == tuple(img.GetSize())
    if img.GetDimension() <= 3:
        np.testing.assert_allclose(attrs["affine"], owner_affine(img), rtol=0, atol=1e-9)
        assert attrs["affine_frame"] == "LPS"
    else:
        assert attrs["affine"] is None
    return got, attrs, img


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(5, 6, 7), (6, 7), (1, 6, 7), (3, 1, 4)])
@pytest.mark.parametrize("ext", [".gipl", ".gipl.gz"])
def test_sitk_written_files(tmp_path, dtype, shape, ext):
    img = sitk.GetImageFromArray(sample(shape, dtype))
    img.SetSpacing(tuple(0.5 + 0.25 * i for i in range(img.GetDimension())))
    img.SetOrigin(tuple(1.5 - 2.0 * i for i in range(img.GetDimension())))
    if img.GetDimension() == 3:  # a direction GIPL cannot store: ITK reads it back as identity
        img.SetDirection((0, 1, 0, -1, 0, 0, 0, 0, 1))
    p = tmp_path / f"v{ext}"
    sitk.WriteImage(img, str(p))
    _got, attrs, back = check(p)
    assert attrs["compressed"] == (ext == ".gipl.gz")
    assert back.GetDirection()[:3] == (1.0, 0.0, 0.0)
    assert attrs["disk_dtype"] == np.dtype(dtype).name


@pytest.mark.parametrize("ext", [".gipl", ".gipl.gz"])
def test_plane_selector_and_into(tmp_path, ext):
    img = sitk.GetImageFromArray(sample((4, 5, 6), np.int16))
    p = tmp_path / f"v{ext}"
    sitk.WriteImage(img, str(p))
    full, _ = native.read_gipl(str(p))
    for k in (0, 2, -1):
        plane, attrs = native.read_gipl(str(p), (Ellipsis, k))
        assert np.array_equal(plane, full[..., k])
        assert attrs["shape_on_disk"] == (6, 5, 4)
    out = np.empty(full.shape, full.dtype, order="F")
    native.read_gipl_into(str(p), out)
    assert np.array_equal(out, full)
    with pytest.raises(IndexError):
        native.read_gipl(str(p), (Ellipsis, 4))


def test_nonfinite_float_payload_is_bitwise(tmp_path):
    a = np.array([np.nan, np.inf, -np.inf, -0.0, 1e-45, 3.4e38], np.float32).reshape(6, 1, 1)
    img = sitk.GetImageFromArray(a)
    p = tmp_path / "v.gipl"
    sitk.WriteImage(img, str(p))
    check(p)


@pytest.mark.parametrize("dtype", DTYPES)
def test_negative_pixdim_and_origin_2d_3d_4d(tmp_path, dtype):
    for dims, pix, org in [
        ((4, 3, 2, 1), (-0.5, 0.7, -1.3, 1.0), (1.0, -2.0, 3.0, 0.0)),
        ((4, 3, 0, 0), (-1.0, -2.0, 3.0, 1.0), (5.0, 6.0, 7.0, 8.0)),
        ((4, 3, 2, 3), (-1.0, 2.0, -3.0, -4.0), (1.0, 2.0, 3.0, 4.0)),
        ((4, 3, 1, 2), (1.0, 2.0, 3.0, 4.0), (1.0, 2.0, 3.0, 4.0)),
    ]:
        p = craft(tmp_path / "c.gipl", dims, dtype, pix=pix, origin=org)
        check(p)
        pg = tmp_path / "c.gipl.gz"
        pg.write_bytes(gzip.compress(p.read_bytes(), 6, mtime=0))
        check(pg)


def test_binary_code_and_gz_by_content(tmp_path):
    p = tmp_path / "b.gipl"
    p.write_bytes(header((4, 3, 2, 1), 1) + bytes(range(24)))
    check(p)
    # ITK finds the gzip stream through the name; here the magic decides, so a misnamed file reads
    q = tmp_path / "misnamed.gipl"
    q.write_bytes(gzip.compress(p.read_bytes(), 6, mtime=0))
    got, _ = native.read_gipl(str(q))
    same(got, sitk.GetArrayFromImage(sitk.ReadImage(str(p))))


def test_trailing_bytes_are_ignored(tmp_path):
    p = craft(tmp_path / "t.gipl", (4, 3, 2, 1), np.int16)
    p.write_bytes(p.read_bytes() + b"tail" * 100)
    check(p)


# --- planted violations -------------------------------------------------------------------------


def raises(path, exc, match=None):
    with pytest.raises(exc) as e:
        native.read_gipl(str(path))
    assert str(path) in str(e.value)
    return e.value


def test_truncated_body_raises_naming_the_path(tmp_path):
    p = craft(tmp_path / "short.gipl", (4, 3, 2, 1), np.int16)
    p.write_bytes(p.read_bytes()[:-1])
    raises(p, ValueError)
    # ITK returns the short read without an error
    assert sitk.GetArrayFromImage(sitk.ReadImage(str(p))).shape == (2, 3, 4)
    z = tmp_path / "short.gipl.gz"
    z.write_bytes(gzip.compress(p.read_bytes(), 6, mtime=0))
    raises(z, ValueError)


def test_truncated_gzip_stream_raises(tmp_path):
    p = craft(tmp_path / "ok.gipl", (40, 30, 20, 1), np.int16, data=sample(24000, np.int16))
    z = tmp_path / "cut.gipl.gz"
    blob = gzip.compress(p.read_bytes(), 6, mtime=0)
    z.write_bytes(blob[: len(blob) // 2])
    raises(z, (ValueError, OSError))


@pytest.mark.parametrize("n", [0, 1, 100, 255])
def test_short_header_raises(tmp_path, n):
    p = tmp_path / "h.gipl"
    p.write_bytes(header()[:n])
    raises(p, ValueError)
    z = tmp_path / "h.gipl.gz"
    z.write_bytes(gzip.compress(header()[:n], 6, mtime=0))
    raises(z, ValueError)


@pytest.mark.parametrize("magic", [0, 1, 4026526129, 719555001])
def test_bad_magic_raises(tmp_path, magic):
    p = tmp_path / "m.gipl"
    p.write_bytes(header(magic=magic) + bytes(48))
    raises(p, ValueError)
    with pytest.raises(RuntimeError):  # ITK finds no reader for it either
        sitk.ReadImage(str(p))


@pytest.mark.parametrize("code", [0, 2, 3, 200, 201, 65535])
def test_unknown_type_code_raises(tmp_path, code):
    p = tmp_path / "t.gipl"
    p.write_bytes(header(code=code) + bytes(96))
    raises(p, ValueError)


@pytest.mark.parametrize("code", [31, 32, 144, 160, 192, 193])
def test_unread_type_code_is_refused_as_itk_refuses_it(tmp_path, code):
    p = tmp_path / "t.gipl"
    p.write_bytes(header(code=code) + bytes(96))
    raises(p, NotImplementedError)
    with pytest.raises(RuntimeError):
        sitk.ReadImage(str(p))


@pytest.mark.parametrize(
    "kw",
    [
        {"dims": (0, 3, 2, 1)},
        {"dims": (4, 0, 2, 1)},
        {"dims": (4, 3, 0, 2)},
        {"pix": (0.0, 1.0, 1.0, 1.0)},
        {"pix": (1.0, 1.0, 0.0, 1.0)},
        {"pix": (float("nan"), 1.0, 1.0, 1.0)},
        {"pix": (float("inf"), 1.0, 1.0, 1.0)},
    ],
)
def test_degenerate_header_raises(tmp_path, kw):
    p = tmp_path / "d.gipl"
    p.write_bytes(header(**kw) + bytes(200))
    raises(p, ValueError)


def test_missing_file_raises_oserror(tmp_path):
    p = tmp_path / "absent.gipl"
    with pytest.raises(OSError):
        native.read_gipl(str(p))


def test_bad_selector_raises(tmp_path):
    p = craft(tmp_path / "s.gipl", (4, 3, 2, 1), np.int16)
    with pytest.raises(ValueError):
        native.read_gipl(str(p), (1.5, 2))
