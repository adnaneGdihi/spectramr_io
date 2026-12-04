"""MetaImage reader vs SimpleITK 2.5.8: data bit-exact, LPS affine within 1e-9, planted refusals.

Arrays come back in file axis order (DimSize, x first) and Fortran layout, so the oracle's
(z, y, x) array is transposed before comparing.
"""

import zlib

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")
sitk = pytest.importorskip("SimpleITK", reason="oracle: pip install SimpleITK into a private dir")

MET = {
    np.dtype(np.int8): "MET_CHAR",
    np.dtype(np.uint8): "MET_UCHAR",
    np.dtype(np.int16): "MET_SHORT",
    np.dtype(np.uint16): "MET_USHORT",
    np.dtype(np.int32): "MET_INT",
    np.dtype(np.uint32): "MET_UINT",
    np.dtype(np.int64): "MET_LONG_LONG",
    np.dtype(np.uint64): "MET_ULONG_LONG",
    np.dtype(np.float32): "MET_FLOAT",
    np.dtype(np.float64): "MET_DOUBLE",
}


def _data(shape, dtype, seed=0):
    r = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return (r.standard_normal(shape) * 100).astype(dtype)
    info = np.iinfo(dtype)
    return r.integers(info.min, info.max, shape, endpoint=True, dtype=dtype)


def _rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((3, 3)))
    return q * np.sign(np.linalg.det(q))


def _mha_text(dims, dtype, *, tm, offset, spacing, big=False, compressed=None, channels=None):
    lines = [
        "ObjectType = Image",
        f"NDims = {len(dims)}",
        "BinaryData = True",
        f"BinaryDataByteOrderMSB = {'True' if big else 'False'}",
        "TransformMatrix = " + " ".join(f"{v:.17g}" for v in np.ravel(tm)),
        "Offset = " + " ".join(f"{v:.17g}" for v in offset),
        "ElementSpacing = " + " ".join(f"{v:.17g}" for v in spacing),
        "DimSize = " + " ".join(str(d) for d in dims),
        f"ElementType = {MET[np.dtype(dtype)]}",
    ]
    if channels is not None:
        lines.insert(0, f"ElementNumberOfChannels = {channels}")
    if compressed is not None:
        lines.append("CompressedData = True")
        lines.append(f"CompressedDataSize = {len(compressed)}")
    return "\n".join(lines) + "\n"


def write_mha(path, arr, *, tm=None, offset=(0, 0, 0), spacing=None, big=False, compress=False):
    """A single-file .mha: `arr` in file order (x first), optionally zlib and/or big-endian."""
    dims = arr.shape
    tm = np.eye(len(dims)) if tm is None else tm
    spacing = (1.0,) * len(dims) if spacing is None else spacing
    order = ">" if big else "<"
    stored = arr.astype(arr.dtype.newbyteorder(order)).tobytes(order="F")
    body = zlib.compress(stored, 6) if compress else stored
    head = _mha_text(
        dims,
        arr.dtype,
        tm=tm,
        offset=offset,
        spacing=spacing,
        big=big,
        compressed=body if compress else None,
    )
    path.write_bytes(head.encode() + b"ElementDataFile = LOCAL\n" + body)
    return path


def sitk_image(zyx, *, spacing, origin, direction):
    img = sitk.GetImageFromArray(zyx)
    img.SetSpacing(tuple(float(s) for s in spacing))
    img.SetOrigin(tuple(float(o) for o in origin))
    img.SetDirection(tuple(float(v) for v in np.ravel(direction)))
    return img


def sitk_affine(img):
    d = np.array(img.GetDirection()).reshape(img.GetDimension(), img.GetDimension())
    s = np.array(img.GetSpacing())
    m = np.eye(4)
    n = img.GetDimension()
    m[:n, :n] = d * s
    m[:n, 3] = img.GetOrigin()
    return m


@pytest.mark.parametrize("dtype", list(MET))
@pytest.mark.parametrize("ext", [".mha", ".mhd+raw", ".mhd+zraw"])
def test_matches_simpleitk_data_and_affine(tmp_path, dtype, ext):
    zyx = _data((5, 6, 7), dtype, seed=3)
    spacing, origin = (0.5, 0.7, 2.0), (10.0, -20.0, 30.0)
    direction = _rotation(7)
    img = sitk_image(zyx, spacing=spacing, origin=origin, direction=direction)
    if ext == ".mha":
        path = tmp_path / "v.mha"
        sitk.WriteImage(img, str(path), useCompression=True)
    else:
        path = tmp_path / "v.mhd"
        sitk.WriteImage(img, str(path), useCompression=ext == ".mhd+zraw")
    ref = sitk.ReadImage(str(path))
    got, attrs = native.read_metaimage(str(path))
    assert got.flags["F_CONTIGUOUS"]
    np.testing.assert_array_equal(got, sitk.GetArrayFromImage(ref).T)
    aff = dict(attrs)["affine"]
    np.testing.assert_allclose(aff, sitk_affine(ref), rtol=0, atol=1e-9)
    assert dict(attrs)["affine_frame"] == "LPS"


def test_handwritten_big_endian_and_zlib_are_swapped_and_exact(tmp_path):
    arr = _data((4, 3, 2), np.int16, seed=5)
    for compress in (False, True):
        p = write_mha(tmp_path / f"be_{compress}.mha", arr, big=True, compress=compress)
        got, attrs = native.read_metaimage(str(p))
        np.testing.assert_array_equal(got, arr)
        assert dict(attrs)["compressed"] is compress


def test_last_axis_slice_matches_simpleitk(tmp_path):
    zyx = _data((5, 6, 7), np.uint16, seed=9)
    img = sitk_image(zyx, spacing=(1, 1, 1), origin=(0, 0, 0), direction=np.eye(3))
    path = tmp_path / "s.mha"
    sitk.WriteImage(img, str(path), useCompression=True)
    got, attrs = native.read_metaimage(str(path), (Ellipsis, 2))
    np.testing.assert_array_equal(got, zyx[2].T)
    assert got.shape == (7, 6)
    assert dict(attrs)["shape_on_disk"] == (7, 6, 5)


def test_two_d_gets_unit_z_axis_like_itk(tmp_path):
    yx = _data((6, 7), np.float32, seed=2)
    img = sitk_image(yx, spacing=(0.3, 0.4), origin=(1.0, 2.0), direction=np.eye(2))
    path = tmp_path / "two.mha"
    sitk.WriteImage(img, str(path), useCompression=False)
    got, attrs = native.read_metaimage(str(path))
    np.testing.assert_array_equal(got, yx.T)
    ref = sitk.ReadImage(str(path))
    np.testing.assert_allclose(dict(attrs)["affine"], sitk_affine(ref), rtol=0, atol=1e-9)


def test_selection_out_of_range_raises(tmp_path):
    p = write_mha(tmp_path / "o.mha", _data((2, 2, 2), np.uint8))
    with pytest.raises(IndexError, match="out of range"):
        native.read_metaimage(str(p), (Ellipsis, 2))


def test_external_data_file_outside_the_directory_is_refused(tmp_path):
    (tmp_path / "h.mhd").write_text(
        "NDims = 2\nDimSize = 2 2\nElementType = MET_UCHAR\nElementDataFile = ../x.raw\n"
    )
    with pytest.raises(ValueError, match="relative path"):
        native.read_metaimage(str(tmp_path / "h.mhd"))


def test_truncated_raw_body_raises(tmp_path):
    p = write_mha(tmp_path / "t.mha", _data((4, 4, 4), np.uint8))
    p.write_bytes(p.read_bytes()[:-3])
    with pytest.raises(ValueError, match="declares"):
        native.read_metaimage(str(p))


_BASE = "NDims = 3\nDimSize = 2 2 2\nElementType = MET_UCHAR\n"


@pytest.mark.parametrize(
    ("head", "exc", "match"),
    [
        (
            "NDims = 3\nDimSize = 2 2 2\nElementType = MET_LONG\n",
            NotImplementedError,
            "platform-dependent",
        ),
        (_BASE + "ElementNumberOfChannels = 2\n", NotImplementedError, "multi-channel"),
        (_BASE + "Rotation = 0 0 1\n", NotImplementedError, "Rotation"),
        (_BASE + "BinaryData = False\n", NotImplementedError, "ASCII"),
    ],
)
def test_refused_header_keys_raise(tmp_path, head, exc, match):
    p = tmp_path / "r.mha"
    p.write_bytes((head + "ElementDataFile = LOCAL\n").encode() + bytes(8))
    with pytest.raises(exc, match=match):
        native.read_metaimage(str(p))


def test_zlib_declared_longer_than_stream_raises(tmp_path):
    arr = _data((8, 8, 4), np.uint8)
    body = zlib.compress(arr.tobytes(order="F"), 6)
    head = (
        _BASE.replace("2 2 2", "8 8 4")
        + f"CompressedData = True\nCompressedDataSize = {len(body) + 1}\n"
    )
    p = tmp_path / "z.mha"
    p.write_bytes((head + "ElementDataFile = LOCAL\n").encode() + body + b"\x00")
    with pytest.raises(ValueError, match="declared compressed"):
        native.read_metaimage(str(p))


def test_itk_synonyms_header_size_and_ignored_keys_match_simpleitk(tmp_path):
    arr = _data((2, 3, 4), np.uint8, seed=21)
    raw = arr.tobytes(order="F")
    (tmp_path / "v.raw").write_bytes(b"JUNKJUNK" + raw)
    for offset_key in ("HeaderSize = 8", "HeaderSize = -1"):
        mhd = tmp_path / "s.mhd"
        mhd.write_text(
            "ObjectType = Image\nNDims = 3\nBinaryData = True\n"
            f"{offset_key}\nElementSize = 0.5 0.7 2\nOrigin = 10 -20 30\n"
            "Orientation = 0 1 0 1 0 0 0 0 1\nCenterOfRotation = 1 2 3\n"
            "DimSize = 2 3 4\nElementType = MET_UCHAR\nElementDataFile = v.raw\n"
        )
        got, attrs = native.read_metaimage(str(mhd))
        ref = sitk.ReadImage(str(mhd))
        np.testing.assert_array_equal(got, arr)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(ref).T, got)
        np.testing.assert_allclose(dict(attrs)["affine"], sitk_affine(ref), rtol=0, atol=1e-9)


def test_agreeing_synonyms_are_accepted_and_disagreeing_ones_raise(tmp_path):
    arr = _data((2, 2), np.uint8, seed=3)
    head = "ObjectType = Image\nNDims = 2\nDimSize = 2 2\nElementType = MET_UCHAR\n"
    ok = tmp_path / "ok.mhd"
    ok.write_bytes(
        (head + "Offset = 1 2\nOrigin = 1 2\nElementDataFile = LOCAL\n").encode()
        + arr.tobytes(order="F")
    )
    _, attrs = native.read_metaimage(str(ok))
    assert dict(attrs)["origin"] == (1.0, 2.0)
    bad = tmp_path / "bad.mhd"
    bad.write_bytes(
        (head + "Offset = 1 2\nOrigin = 3 4\nElementDataFile = LOCAL\n").encode() + bytes(4)
    )
    with pytest.raises(ValueError, match="conflicting"):
        native.read_metaimage(str(bad))


@pytest.mark.parametrize(
    ("extra", "name", "exc", "match"),
    [
        ("ElementDataFile = LIST 2\n", "l.raw", NotImplementedError, "lists"),
        ("ElementDataFile = v%03d.raw 0 1 1\n", "v.raw", NotImplementedError, "patterns"),
        ("HeaderSize = 4\nElementDataFile = LOCAL\n", "x", NotImplementedError, "HeaderSize"),
    ],
)
def test_refused_data_file_forms_raise(tmp_path, extra, name, exc, match):
    head = "ObjectType = Image\nNDims = 2\nDimSize = 2 2\nElementType = MET_UCHAR\n" + extra
    p = tmp_path / "r.mhd"
    p.write_bytes((head).encode() + bytes(16))
    with pytest.raises(exc, match=match):
        native.read_metaimage(str(p))
