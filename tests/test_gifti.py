"""``read_gifti`` against nibabel's ``darrays[0].data`` cast to float32, bit for bit, in every
encoding, byte order, indexing order and datatype; the refusals nibabel does not make."""

import base64
import zlib

import nibabel as nib
import numpy as np
import pytest
from nibabel import gifti

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

ENCODINGS = ["ASCII", "B64BIN", "B64GZ"]
_NAMES = {"float32": "NIFTI_TYPE_FLOAT32", "int32": "NIFTI_TYPE_INT32", "uint8": "NIFTI_TYPE_UINT8"}


def _oracle(path):
    return np.asarray(nib.load(str(path)).darrays[0].data, dtype=np.float32)


def _same(got, want):
    assert got.dtype == np.float32 and got.shape == want.shape
    assert np.array_equal(got.view(np.uint32), np.ascontiguousarray(want).view(np.uint32))


def _data(dtype, shape, seed=0):
    r = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return (r.standard_normal(shape) * 10.0 ** r.integers(-5, 6, shape)).astype(dtype)
    info = np.iinfo(dtype)
    return r.integers(info.min, info.max, shape, dtype=dtype, endpoint=True)


def _write(path, arrays, *, enc, endian="little", order="C"):
    das = [
        gifti.GiftiDataArray(a, datatype=a.dtype, encoding=enc, endian=endian, ordering=order)
        for a in arrays
    ]
    gifti.GiftiImage(darrays=das).to_filename(str(path))


@pytest.mark.parametrize("enc", ENCODINGS)
@pytest.mark.parametrize("endian", ["little", "big"])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", ["float32", "int32", "uint8"])
def test_matches_nibabel(tmp_path, enc, endian, order, dtype):
    if enc == "ASCII" and order == "F":
        pytest.skip("multi-line column-major text is refused, see test_ascii_column_major")
    a = _data(dtype, (7, 3) if enc == "ASCII" else (7, 3, 2))  # nibabel writes ASCII 2-D only
    p = tmp_path / "a.gii"
    _write(p, [a, a * 0 + 1], enc=enc, endian=endian, order=order)
    got = native.read_gifti(p)
    _same(got, _oracle(p))
    assert got.flags["F_CONTIGUOUS"] == (order == "F" and got.ndim > 1)


def _hand(path, dtype, enc, data, dims, *, order="RowMajorOrder", endian="LittleEndian", extra=""):
    d = "".join(f' Dim{i}="{n}"' for i, n in enumerate(dims))
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?><GIFTI Version="1.0" NumberOfDataArrays="1">'
        f'<DataArray Intent="NIFTI_INTENT_NONE" DataType="{dtype}" ArrayIndexingOrder="{order}" '
        f'Dimensionality="{len(dims)}"{d} Encoding="{enc}" Endian="{endian}"{extra}>'
        f"<Data>{data}</Data></DataArray></GIFTI>"
    )
    return path


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_ascii_decimal_rounding_matches_nibabel(tmp_path, dtype):
    r = np.random.default_rng(1)
    vals = r.standard_normal(4000) * 10.0 ** r.integers(-45, 39, 4000)
    text = (
        "\n".join(f"{v:.17g}" for v in vals)
        + "\n0\n-0.0\n1e-46\n3.4028236e38\n3.4028235e38\n1e39\n"
    )
    n = vals.size + 6
    p = _hand(
        tmp_path / "a.gii", _NAMES.get(dtype, "NIFTI_TYPE_" + dtype.upper()), "ASCII", text, [n]
    )
    _same(native.read_gifti(p), _oracle(p))


def test_ascii_column_major(tmp_path):
    # nibabel reads text lines as rows whatever the order, so a multi-line text is ambiguous: refused.
    kw = {"order": "ColumnMajorOrder"}
    p = _hand(tmp_path / "a.gii", "NIFTI_TYPE_FLOAT32", "ASCII", "1 2 3 4 5 6", [3, 2], **kw)
    _same(native.read_gifti(p), _oracle(p))
    assert native.read_gifti(p).flags["F_CONTIGUOUS"]
    p = _hand(tmp_path / "b.gii", "NIFTI_TYPE_FLOAT32", "ASCII", "1 2\n3 4\n5 6", [3, 2], **kw)
    with pytest.raises(NotImplementedError, match="ColumnMajorOrder"):
        native.read_gifti(p)
    p = _hand(tmp_path / "c.gii", "NIFTI_TYPE_FLOAT32", "ASCII", "1\n2\n3", [3], **kw)
    _same(native.read_gifti(p), _oracle(p))


def test_ascii_integers_and_nonfinite(tmp_path):
    p = _hand(tmp_path / "i.gii", "NIFTI_TYPE_INT32", "ASCII", "-5 +7 2147483647", [3])
    _same(native.read_gifti(p), _oracle(p))
    p = _hand(tmp_path / "f.gii", "NIFTI_TYPE_FLOAT32", "ASCII", "nan inf -inf", [3])
    _same(native.read_gifti(p), _oracle(p))


@pytest.mark.parametrize(
    "dtype", ["int8", "int16", "uint16", "uint32", "int64", "uint64", "float64"]
)
def test_other_datatypes_match_nibabel(tmp_path, dtype):
    a = _data(dtype, (5, 4))
    raw = a.astype(a.dtype.newbyteorder(">")).tobytes()
    name = "NIFTI_TYPE_" + dtype.upper()
    for enc, data in [
        ("Base64Binary", base64.b64encode(raw)),
        ("GZipBase64Binary", base64.b64encode(zlib.compress(raw))),
    ]:
        p = _hand(tmp_path / "a.gii", name, enc, data.decode(), [5, 4], endian="BigEndian")
        _same(native.read_gifti(p), _oracle(p))


def test_base64_may_be_wrapped_in_whitespace(tmp_path):
    a = _data("float32", (40,))
    text = base64.encodebytes(a.tobytes()).decode()
    p = _hand(tmp_path / "a.gii", "NIFTI_TYPE_FLOAT32", "Base64Binary", "\n  " + text, [40])
    _same(native.read_gifti(p), _oracle(p))


@pytest.mark.parametrize("order", ["RowMajorOrder", "ColumnMajorOrder"])
def test_external_file_matches_nibabel(tmp_path, order):
    a = _data("float32", (6, 5))
    (tmp_path / "v.bin").write_bytes(b"\x01" * 12 + a.tobytes())
    extra = ' ExternalFileName="v.bin" ExternalFileOffset="12"'
    p = _hand(
        tmp_path / "a.gii",
        "NIFTI_TYPE_FLOAT32",
        "ExternalFileBinary",
        "",
        [6, 5],
        order=order,
        extra=extra,
    )
    _same(native.read_gifti(p), _oracle(p))


def test_only_the_first_array_is_read(tmp_path):
    a, b = _data("float32", (9, 3), 1), _data("float32", (4,), 2)
    p = tmp_path / "a.gii"
    _write(p, [a, b], enc="B64GZ")
    _same(native.read_gifti(p), a)
    # Everything after the first array may be garbage: it is never parsed.
    text = p.read_text()
    cut = text.index("</DataArray>") + len("</DataArray>")
    q = tmp_path / "cut.gii"
    q.write_text(text[:cut] + "<DataArray DataType='BAD'><Data>!!</Data>")
    _same(native.read_gifti(q), a)


def test_attributes_and_markup_around_the_data_do_not_matter(tmp_path):
    a = _data("float32", (3,))
    text = base64.b64encode(a.tobytes()).decode()
    p = tmp_path / "a.gii"
    p.write_text(
        "<?xml version='1.0'?><!DOCTYPE GIFTI SYSTEM 'g.dtd'><!-- <DataArray> --><GIFTI Version='1.0'>"
        "<MetaData><MD><Name>n</Name><Value>v</Value></MD></MetaData><LabelTable/>"
        "<DataArray Intent='NIFTI_INTENT_NONE' DataType='NIFTI_TYPE_FLOAT32' "
        "ArrayIndexingOrder='RowMajorOrder' Dimensionality='1' Dim0='3' Encoding='Base64Binary' "
        "Endian='LittleEndian' ExternalFileName='' ExternalFileOffset='0'><MetaData/>"
        f"<CoordinateSystemTransformMatrix><MatrixData>1 0 0 0</MatrixData></CoordinateSystemTransformMatrix>"
        f"<Data><![CDATA[{text}]]></Data></DataArray></GIFTI>"
    )
    _same(native.read_gifti(p), a)


def _bad(tmp_path, exc, **kw):
    kw.setdefault("dtype", "NIFTI_TYPE_FLOAT32")
    kw.setdefault("enc", "ASCII")
    kw.setdefault("data", "1 2")
    kw.setdefault("dims", [2])
    with pytest.raises(exc):
        native.read_gifti(
            _hand(
                tmp_path / "bad.gii",
                kw.pop("dtype"),
                kw.pop("enc"),
                kw.pop("data"),
                kw.pop("dims"),
                **kw,
            )
        )


def test_unknown_values_raise_where_nibabel_defaults_or_fails(tmp_path):
    _bad(tmp_path, ValueError, enc="Hex")
    _bad(tmp_path, ValueError, dtype="NIFTI_TYPE_RGB24")
    _bad(tmp_path, ValueError, dtype="NIFTI_TYPE_COMPLEX64")
    _bad(tmp_path, ValueError, order="Diagonal")
    _bad(tmp_path, ValueError, endian="Middle")
    _bad(tmp_path, ValueError, enc="Base64Binary", extra="", data="AAAA", dims=[2])


def test_wrong_amount_of_data_raises(tmp_path):
    _bad(tmp_path, ValueError, data="1 2 3")
    _bad(tmp_path, ValueError, data="1")
    _bad(tmp_path, ValueError, data="1 two")
    _bad(tmp_path, ValueError, dtype="NIFTI_TYPE_UINT8", data="1 256")
    raw = base64.b64encode(zlib.compress(b"\0" * 4)).decode()
    _bad(tmp_path, ValueError, enc="GZipBase64Binary", data=raw)
    _bad(tmp_path, ValueError, enc="Base64Binary", data="AAAAAAAAAAAAAA!!")


def test_no_data_array_raises(tmp_path):
    p = tmp_path / "e.gii"
    p.write_text('<GIFTI Version="1.0" NumberOfDataArrays="0"/>')
    with pytest.raises(ValueError, match="no DataArray"):
        native.read_gifti(p)
    p.write_text("<GIFTI><DataArray DataType='NIFTI_TYPE_FLOAT32'></DataArray></GIFTI>")
    with pytest.raises(ValueError, match="no Data"):
        native.read_gifti(p)


def test_gzip_and_missing_files_raise(tmp_path):
    p = tmp_path / "a.gii.gz"
    p.write_bytes(b"\x1f\x8b\x08\x00")
    with pytest.raises(NotImplementedError):
        native.read_gifti(p)
    with pytest.raises(OSError):
        native.read_gifti(tmp_path / "none.gii")


def test_external_paths_stay_below_the_file(tmp_path):
    (tmp_path / "secret.bin").write_bytes(bytes(16))
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "ok.bin").write_bytes(bytes(range(4)))
    kw = {"enc": "ExternalFileBinary", "dtype": "NIFTI_TYPE_UINT8", "data": "", "dims": [4]}
    (sub / "link.bin").symlink_to(tmp_path / "secret.bin")
    for name in ["../secret.bin", str(tmp_path / "secret.bin"), "link.bin", "sub/../../secret.bin"]:
        p = _hand(
            sub / "a.gii",
            "NIFTI_TYPE_UINT8",
            "ExternalFileBinary",
            "",
            [4],
            extra=f' ExternalFileName="{name}"',
        )
        with pytest.raises(ValueError):
            native.read_gifti(p)
    p = _hand(sub / "a.gii", kw["dtype"], kw["enc"], "", [4], extra=' ExternalFileName="ok.bin"')
    assert native.read_gifti(p).tolist() == [0.0, 1.0, 2.0, 3.0]
    # Too short for the declared dims, with the offset counted.
    p = _hand(
        sub / "s.gii",
        kw["dtype"],
        kw["enc"],
        "",
        [4],
        extra=' ExternalFileName="ok.bin" ExternalFileOffset="1"',
    )
    with pytest.raises(ValueError):
        native.read_gifti(p)


def test_inflation_bomb_is_refused(tmp_path):
    raw = base64.b64encode(zlib.compress(bytes(1000))).decode()
    n = 4_000_000_000_000
    _bad(tmp_path, ValueError, enc="GZipBase64Binary", data=raw, dims=[n])
    _bad(tmp_path, ValueError, enc="Base64Binary", data=raw, dims=[2**62, 4])
