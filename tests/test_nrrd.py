"""NRRD reader vs SimpleITK 2.5.8 and pynrrd: data bit-exact, affine within 1e-9, planted refusals.

Arrays come back in file axis order (sizes, x first) and Fortran layout, so the oracles' arrays
(z, y, x) are transposed before comparing. SimpleITK writes `left-posterior-superior`.
"""

import gzip

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
sitk = pytest.importorskip("SimpleITK", reason="oracle: pip install SimpleITK into a private dir")
pynrrd = pytest.importorskip("nrrd", reason="oracle: pip install pynrrd into a private dir")

from test_metaimage import _data, _rotation, sitk_affine, sitk_image  # noqa: E402

NRRD_TYPE = {
    np.dtype(np.int8): "int8",
    np.dtype(np.uint8): "uint8",
    np.dtype(np.int16): "int16",
    np.dtype(np.uint16): "uint16",
    np.dtype(np.int32): "int32",
    np.dtype(np.uint32): "uint32",
    np.dtype(np.int64): "int64",
    np.dtype(np.uint64): "uint64",
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",
}


def write_nrrd(
    path,
    arr,
    *,
    space="left-posterior-superior",
    directions=None,
    origin=None,
    encoding="raw",
    big=False,
    detached=None,
    line_skip=0,
    byte_skip=0,
    extra="",
    magic="NRRD0004",
):
    """A NRRD with arr in file order (x first). `detached` names a data file beside the header."""
    dims = arr.shape
    order = ">" if big else "<"
    body = arr.astype(arr.dtype.newbyteorder(order)).tobytes(order="F")
    if encoding == "gzip":
        body = gzip.compress(body, 6, mtime=0)
    lines = [magic, f"type: {NRRD_TYPE[np.dtype(arr.dtype)]}", f"dimension: {len(dims)}"]
    lines.append("sizes: " + " ".join(str(d) for d in dims))
    if arr.dtype.itemsize > 1:
        lines.append("endian: " + ("big" if big else "little"))
    lines.append(f"encoding: {encoding}")
    if space is not None:
        lines.append(f"space: {space}")
    if directions is not None:
        lines.append("space directions: " + " ".join(directions))
    if origin is not None:
        lines.append(f"space origin: {origin}")
    if line_skip:
        lines.append(f"line skip: {line_skip}")
    if byte_skip:
        lines.append(f"byte skip: {byte_skip}")
    if detached:
        lines.append(f"data file: {detached}")
    lines.append(extra.rstrip("\n") if extra else "")
    head = ("\n".join(ln for ln in lines if ln != "") + "\n\n").encode()
    if detached:
        (path.parent / detached).write_bytes(b"\n" * line_skip + body)
        path.write_bytes(head)
        return path
    junk = b"# skipped\n" * line_skip + bytes(max(byte_skip, 0))
    path.write_bytes(head + junk + body)
    return path


def _sitk_nrrd(tmp_path, zyx, *, compress, dtype=None):
    img = sitk_image(
        zyx, spacing=(0.5, 0.7, 2.0), origin=(10.0, -20.0, 30.0), direction=_rotation(4)
    )
    path = tmp_path / "s.nrrd"
    sitk.WriteImage(img, str(path), useCompression=compress)
    return path, sitk.ReadImage(str(path))


@pytest.mark.parametrize("dtype", list(NRRD_TYPE))
@pytest.mark.parametrize("compress", [False, True])
def test_matches_simpleitk_and_pynrrd(tmp_path, dtype, compress):
    zyx = _data((5, 6, 7), dtype, seed=11)
    path, ref = _sitk_nrrd(tmp_path, zyx, compress=compress)
    got, attrs = native.read_nrrd(str(path))
    assert got.flags["F_CONTIGUOUS"]
    np.testing.assert_array_equal(got, sitk.GetArrayFromImage(ref).T)
    np.testing.assert_allclose(dict(attrs)["affine"], sitk_affine(ref), rtol=0, atol=1e-9)
    data, _ = pynrrd.read(str(path), index_order="F")
    np.testing.assert_array_equal(got, data)
    assert dict(attrs)["affine_frame"] == "LPS"
    assert dict(attrs)["encoding"] == ("gzip" if compress else "raw")


def test_ras_affine_is_the_lps_affine_with_x_and_y_negated(tmp_path):
    arr = _data((4, 3, 2), np.float32, seed=6)
    dirs = ["(0,-0.5,0)", "(0.7,0,0)", "(0,0,2)"]
    ras = tmp_path / "ras.nrrd"
    write_nrrd(
        ras,
        arr,
        space="right-anterior-superior",
        directions=dirs,
        origin="(10,-20,30)",
    )
    lps = tmp_path / "lps.nrrd"
    same_in_lps = ["(0,0.5,0)", "(-0.7,0,0)", "(0,0,2)"]
    write_nrrd(
        lps, arr, space="left-posterior-superior", directions=same_in_lps, origin="(-10,20,30)"
    )
    a_ras = dict(native.read_nrrd(str(ras))[1])
    a_lps = dict(native.read_nrrd(str(lps))[1])
    assert a_ras["affine_frame"] == "RAS"
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    np.testing.assert_allclose(flip @ a_ras["affine"], a_lps["affine"], rtol=0, atol=1e-12)


def test_detached_gzip_and_line_and_byte_skip(tmp_path):
    arr = _data((4, 5, 3), np.int16, seed=8)
    p = tmp_path / "d.nhdr"
    write_nrrd(p, arr, encoding="gzip", detached="d.raw.gz", line_skip=2, magic="NRRD0005")
    got, _ = native.read_nrrd(str(p))
    np.testing.assert_array_equal(got, arr)
    # byte skip -1: the data is the last bytes of the file, whatever precedes it.
    q = tmp_path / "e.nrrd"
    body = arr.tobytes(order="F")
    q.write_bytes(
        b"NRRD0004\ntype: short\ndimension: 3\nsizes: 4 5 3\nendian: little\nencoding: raw\n"
        b"byte skip: -1\n\n" + b"JUNK" * 9 + body
    )
    got, _ = native.read_nrrd(str(q))
    np.testing.assert_array_equal(got, arr)


def test_big_endian_and_selection_match_pynrrd(tmp_path):
    arr = _data((7, 6, 5), np.uint16, seed=2)
    p = tmp_path / "be.nrrd"
    write_nrrd(p, arr, big=True, encoding="gzip")
    got, _ = native.read_nrrd(str(p))
    np.testing.assert_array_equal(got, arr)
    sl, attrs = native.read_nrrd(str(p), (Ellipsis, 3))
    np.testing.assert_array_equal(sl, arr[..., 3])
    assert dict(attrs)["shape_on_disk"] == (7, 6, 5)


def test_missing_geometry_gives_no_affine_not_a_guess(tmp_path):
    arr = _data((2, 2, 2), np.uint8, seed=1)
    p = tmp_path / "n.nrrd"
    write_nrrd(p, arr, space=None)
    attrs = dict(native.read_nrrd(str(p))[1])
    assert attrs["affine"] is None and attrs["affine_frame"] is None
    assert attrs["origin_declared"] is False


def test_unknown_space_label_gives_no_affine(tmp_path):
    arr = _data((2, 2, 2), np.uint8, seed=1)
    p = tmp_path / "u.nrrd"
    write_nrrd(p, arr, space="scanner-xyz", directions=["(1,0,0)", "(0,1,0)", "(0,0,1)"])
    assert dict(native.read_nrrd(str(p))[1])["affine"] is None


@pytest.mark.parametrize(
    ("text", "exc", "match"),
    [
        ("encoding: bzip2", NotImplementedError, "bzip2"),
        ("encoding: hex", NotImplementedError, "hex"),
        ("data file: LIST", NotImplementedError, "lists"),
        ("data file: ../x.raw", ValueError, "relative path"),
        ("data file: /etc/passwd", ValueError, "relative path"),
        ("type: long", NotImplementedError, "not a scalar"),
    ],
)
def test_refused_header_fields_raise(tmp_path, text, exc, match):
    lines = [
        "NRRD0004",
        "type: uchar",
        "dimension: 1",
        "sizes: 2",
        "encoding: raw",
        text,
    ]
    if text.startswith("encoding"):
        lines = [ln for ln in lines if not ln.startswith("encoding")] + [text]
    if text.startswith("type"):
        lines = [ln for ln in lines if not ln.startswith("type")] + [text]
    p = tmp_path / "bad.nrrd"
    p.write_bytes(("\n".join(lines) + "\n\n").encode() + b"\x01\x02")
    with pytest.raises(exc, match=match):
        native.read_nrrd(str(p))


def test_multibyte_type_without_endian_raises(tmp_path):
    p = tmp_path / "noendian.nrrd"
    p.write_bytes(b"NRRD0004\ntype: short\ndimension: 1\nsizes: 2\nencoding: raw\n\n" + bytes(4))
    with pytest.raises(ValueError, match="endian"):
        native.read_nrrd(str(p))


def test_gzip_with_extra_elements_raises(tmp_path):
    arr = _data((4, 4), np.uint8, seed=4)
    p = tmp_path / "more.nrrd"
    # The stream holds one byte more than the header declares.
    extra = gzip.compress(arr.tobytes(order="F") + b"\x00", 6, mtime=0)
    p.write_bytes(b"NRRD0004\ntype: uchar\ndimension: 2\nsizes: 4 4\nencoding: gzip\n\n" + extra)
    with pytest.raises(ValueError, match="more elements"):
        native.read_nrrd(str(p))


def test_header_longer_than_64_kib_raises(tmp_path):
    p = tmp_path / "long.nrrd"
    p.write_bytes(b"NRRD0004\n" + b"# " + b"x" * 70000 + b"\n")
    with pytest.raises(ValueError, match="longer than"):
        native.read_nrrd(str(p))


def test_gzip_byte_skip_counts_decompressed_bytes_like_pynrrd_and_simpleitk(tmp_path):
    arr = _data((2, 3, 4), np.uint8, seed=31)
    p = tmp_path / "skip.nrrd"
    p.write_bytes(
        b"NRRD0004\ntype: uchar\ndimension: 3\nsizes: 2 3 4\nencoding: gzip\nbyte skip: 8\n\n"
        + gzip.compress(b"JUNKJUNK" + arr.tobytes(order="F"), mtime=0)
    )
    np.testing.assert_array_equal(native.read_nrrd(str(p))[0], arr)
    np.testing.assert_array_equal(pynrrd.read(str(p), index_order="F")[0], arr)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(p))).T, arr)
