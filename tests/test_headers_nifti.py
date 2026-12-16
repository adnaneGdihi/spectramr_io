"""``read_nifti_header`` and ``read_headers`` under the native backend, against nibabel's header.

The oracle is ``readers/nifti.py::headers_nifti`` (``nib.load`` + ``img.affine``, ``get_zooms``,
``get_data_dtype`` and the proxy's effective slope). Every field is compared bitwise over a grid of
dtypes, ranks, form codes, scaling, byte order and container (``.nii``, ``.nii.gz``, pair).
"""

import gzip
import itertools

import nibabel as nib
import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

from spectramr.data.readers import headers, nifti  # noqa: E402

DTYPES = [np.uint8, np.int16, np.uint16, np.int32, np.int64, np.float32, np.float64, np.complex64]
SHAPES = [(5, 6), (5, 6, 7), (5, 6, 7, 3)]
FORMS = ["sform", "qform", "both", "neither"]
OBLIQUE = np.array(
    [[0.0, -1.2, 0.3, 10.0], [0.9, 0.0, 0.1, -20.5], [0.2, 0.1, 2.5, 7.25], [0, 0, 0, 1]]
)


def _image(shape, dtype, form, scaled, endian, klass=nib.Nifti1Image):
    data = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
    img = klass(data, None, header=nib.Nifti1Header(endianness=endian))
    img.header.set_data_dtype(dtype)
    if form in ("sform", "both"):
        img.set_sform(OBLIQUE, code=1)
    else:
        img.set_sform(None, code=0)
    if form in ("qform", "both"):
        img.set_qform(OBLIQUE @ np.diag([1.0, 1.0, 1.0, 1.0]), code=2)
    else:
        img.set_qform(None, code=0)
    zooms = (0.75, 1.5, 3.0, -2.5)[: len(shape)]
    img.header.set_zooms(tuple(abs(z) for z in zooms))
    if len(shape) == 4:
        img.header.set_xyzt_units("mm", "msec")
        img.header["pixdim"][4] = -2.5
    if scaled:
        img.header.set_slope_inter(2.0, -3.0)
    return img


def _save(img, path):
    nib.save(img, str(path))
    return path


def _same(native_header, library_header):
    n, lib = native_header, library_header
    assert n.shape == lib.shape and n.key is None
    assert n.dtype == lib.dtype and n.dtype.str == lib.dtype.str
    assert n.affine.dtype == np.float64 and n.affine.tobytes() == lib.affine.tobytes()
    assert np.asarray(n.zooms).tobytes() == np.asarray(lib.zooms).tobytes()
    assert (n.scl_slope, n.scl_inter) == (lib.scl_slope, lib.scl_inter)


GRID = list(itertools.product(DTYPES, SHAPES, FORMS, [False, True], "<>", [".nii", ".nii.gz"]))


@pytest.mark.parametrize(("dtype", "shape", "form", "scaled", "endian", "suffix"), GRID)
def test_every_field_equals_nibabel(tmp_path, dtype, shape, form, scaled, endian, suffix) -> None:
    if scaled and np.dtype(dtype).kind == "c":
        pytest.skip("nibabel refuses to scale complex data on save")
    p = _save(_image(shape, dtype, form, scaled, endian), tmp_path / f"v{suffix}")
    (got,) = headers.nifti_header(p)
    (want,) = nifti.headers_nifti(p)
    _same(got, want)


def test_the_header_attrs_equal_a_full_read(tmp_path) -> None:
    p = _save(_image((5, 6, 7, 3), np.int16, "both", True, ">"), tmp_path / "v.nii.gz")
    head = native.read_nifti_header(str(p))
    _, meta = native.read_nifti(str(p))
    assert head.keys() == meta.keys()
    for k in head:
        np.testing.assert_array_equal(
            np.asarray(head[k], dtype=object), np.asarray(meta[k], dtype=object)
        )


@pytest.mark.parametrize("endian", "<>")
def test_pair_header(tmp_path, endian) -> None:
    img = _image((5, 6, 7), np.int16, "both", True, endian, klass=nib.Nifti1Pair)
    nib.save(img, str(tmp_path / "v.img"))
    p = tmp_path / "v.hdr"
    (got,) = headers.nifti_header(p)
    (want,) = nifti.headers_nifti(p)
    _same(got, want)
    # A pair reads from its .hdr; the pair magic under a single-file name is still refused.
    want_data = np.asarray(nib.load(str(p), mmap=False).get_fdata())
    assert np.array_equal(native.read_nifti(str(p), dtype="float64")[0], want_data)
    (tmp_path / "single.nii").write_bytes(p.read_bytes())
    with pytest.raises(ValueError, match="pairs"):
        native.read_nifti(str(tmp_path / "single.nii"))


def test_a_truncated_file_still_has_a_header_as_in_nibabel(tmp_path) -> None:
    p = _save(_image((50, 60, 7), np.float32, "sform", False, "<"), tmp_path / "v.nii")
    p.write_bytes(p.read_bytes()[:400])
    (got,) = headers.nifti_header(p)
    _same(got, nifti.headers_nifti(p)[0])
    with pytest.raises(ValueError, match=r"truncated|beyond"):
        native.read_nifti(str(p))


def test_a_gzip_header_read_inflates_only_the_header(tmp_path) -> None:
    """The deflate stream ends past the header: the header reads, the volume does not."""
    p = tmp_path / "v.nii.gz"
    img = _image((64, 64, 64), np.float32, "sform", False, "<")
    img.header.set_data_offset(352)
    raw = (
        img.header.binaryblock
        + b"\0" * 4
        + np.random.default_rng(0).random(64**3).astype("<f4").tobytes()
    )
    gz = gzip.compress(raw, compresslevel=1)
    p.write_bytes(gz[: len(gz) // 2])
    (got,) = headers.nifti_header(p)
    assert got.shape == (64, 64, 64)
    with pytest.raises(ValueError):
        native.read_nifti(str(p))


def test_an_invalid_intercept_raises_as_nibabel_does(tmp_path) -> None:
    img = _image((5, 6), np.int16, "sform", False, "<")
    img.header["scl_slope"], img.header["scl_inter"] = 2.0, np.inf
    p = tmp_path / "v.nii"
    with open(p, "wb") as f:
        img.header.write_to(f)
        f.write(bytes(4 + 60))
    with pytest.raises(nib.spatialimages.HeaderDataError):
        nib.load(str(p))
    with pytest.raises(ValueError, match="invalid scl_inter"):
        native.read_nifti_header(str(p))


def _corrupt(tmp_path, name, edit):
    p = _save(_image((5, 6, 7), np.int16, "sform", False, "<"), tmp_path / "v.nii")
    b = bytearray(p.read_bytes())
    edit(b)
    q = tmp_path / name
    q.write_bytes(bytes(b))
    return q


@pytest.mark.parametrize(
    ("name", "edit", "match"),
    [
        ("short.nii", lambda b: b.__delitem__(slice(200, None)), "ends inside"),
        ("magic.nii", lambda b: b.__setitem__(slice(344, 348), b"xx1\0"), "magic"),
        (
            "dim0.nii",
            lambda b: b.__setitem__(slice(40, 42), (9).to_bytes(2, "little")),
            "dim\\[0\\]",
        ),
        (
            "dtype.nii",
            lambda b: b.__setitem__(slice(70, 72), (3).to_bytes(2, "little")),
            "datatype",
        ),
        (
            "sizeof.nii",
            lambda b: b.__setitem__(slice(0, 4), (12).to_bytes(4, "little")),
            "sizeof_hdr",
        ),
        (
            "ext.nii",
            lambda b: (
                b.__setitem__(slice(348, 352), b"\x01\0\0\0"),
                b.__setitem__(slice(108, 112), np.float32(1 << 20).tobytes()),
                b.__setitem__(slice(352, 360), (1 << 30).to_bytes(4, "little") + bytes(4)),
            ),
            "past the file",
        ),
    ],
)
def test_corrupt_headers_raise_by_name(tmp_path, name, edit, match) -> None:
    with pytest.raises(ValueError, match=match):
        native.read_nifti_header(str(_corrupt(tmp_path, name, edit)))


def test_a_gzip_ending_inside_the_header_raises(tmp_path) -> None:
    p = tmp_path / "v.nii.gz"
    p.write_bytes(gzip.compress(bytes(100)))
    with pytest.raises(ValueError, match="ends inside"):
        native.read_nifti_header(str(p))


def test_read_headers_follows_the_backend(tmp_path, monkeypatch) -> None:
    from spectramr.data.readers import read_headers, reader_backend

    p = _save(_image((5, 6, 7), np.float32, "qform", True, ">"), tmp_path / "v.nii.gz")
    calls = []
    monkeypatch.setattr(reader_backend, "READER_BACKEND", "native")
    monkeypatch.setitem(
        headers.NATIVE_HEADERS, "nifti", lambda q: calls.append(q) or headers.nifti_header(q)
    )
    (got,) = read_headers(p)
    assert calls == [p]
    _same(got, nifti.headers_nifti(p)[0])
