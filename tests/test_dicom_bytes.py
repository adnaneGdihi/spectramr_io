"""`read_dicom` of an in-memory file, and `force=True` (pydicom's `dcmread(force=True)`)."""

import io

import numpy as np
import pytest
from _dicom_oracle import (
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    JPEGBaseline8Bit,
    native,
    pydicom,
    write,
)
from pydicom.dataset import FileMetaDataset

PX = np.arange(-6, 6, dtype=np.int16).reshape(3, 4) * 311


def _file(tmp_path, ts=ExplicitVRLittleEndian, name="a.dcm"):
    return write(tmp_path / name, PX, ts=ts, instance=1)


def _bare(path, implicit):
    """The data set alone, as `dcmread(force=True)` reads a stream without preamble or meta."""
    buf = io.BytesIO()
    ds = pydicom.dcmread(path)
    # Without both, save_as still writes the preamble, DICM and meta group.
    ds.preamble = None
    ds.file_meta = FileMetaDataset()
    ds.save_as(buf, implicit_vr=implicit, little_endian=True, enforce_file_format=False)
    return buf.getvalue()


def _same(a, b):
    (x, xa), (y, ya) = a, b
    assert x.dtype == y.dtype
    np.testing.assert_array_equal(x, y)
    assert xa.keys() == ya.keys()
    for k in xa:
        np.testing.assert_array_equal(xa[k], ya[k], err_msg=k)


@pytest.mark.parametrize("wrap", [bytes, bytearray, memoryview])
@pytest.mark.parametrize("ts", [ExplicitVRLittleEndian, ImplicitVRLittleEndian])
def test_buffer_equals_path_bitwise(tmp_path, wrap, ts):
    path = _file(tmp_path, ts)
    want = native.read_dicom(str(path))
    _same(native.read_dicom(wrap(path.read_bytes())), want)
    _same(native.read_dicom(wrap(path.read_bytes()), force=True), want)
    _same(native.read_dicom(path, force=True), want)


def test_selector_and_float_dtype_apply_to_a_buffer(tmp_path):
    path = _file(tmp_path)
    for kw in ({"selector": (slice(1, None), 2)}, {"float_dtype": "float32"}):
        _same(native.read_dicom(path.read_bytes(), **kw), native.read_dicom(str(path), **kw))


@pytest.mark.parametrize("cut", [128, 132])
def test_stripped_preamble_raises_without_force_and_reads_with_it(tmp_path, cut):
    path = _file(tmp_path)
    data = path.read_bytes()[cut:]
    with pytest.raises(ValueError, match="DICM"):
        native.read_dicom(data)
    _same(native.read_dicom(data, force=True), native.read_dicom(str(path)))
    # The same cut file on disk, through `force` on a path.
    cut_path = tmp_path / "cut.dcm"
    cut_path.write_bytes(data)
    with pytest.raises(ValueError):
        native.read_dicom(str(cut_path))
    _same(native.read_dicom(cut_path, force=True), native.read_dicom(str(path)))


@pytest.mark.parametrize("implicit", [True, False])
def test_bare_data_set_reads_with_force_and_equals_pydicom(tmp_path, implicit):
    path = _file(tmp_path, ImplicitVRLittleEndian if implicit else ExplicitVRLittleEndian)
    data = _bare(path, implicit)
    with pytest.raises(ValueError):
        native.read_dicom(data)
    arr, _ = native.read_dicom(data, force=True)
    oracle = pydicom.dcmread(io.BytesIO(data), force=True)
    # A bare stream names no syntax, so the oracle is told the one it was written in.
    oracle.file_meta.TransferSyntaxUID = (
        ImplicitVRLittleEndian if implicit else ExplicitVRLittleEndian
    )
    ref = oracle.pixel_array
    assert arr.dtype == ref.dtype
    np.testing.assert_array_equal(arr, ref)
    np.testing.assert_array_equal(arr, PX)


def test_meta_group_without_dicm_reads_with_force(tmp_path):
    path = _file(tmp_path)
    _same(native.read_dicom(path.read_bytes()[132:], force=True), native.read_dicom(str(path)))


def test_unsupported_input_raises_even_with_force(tmp_path):
    jpeg = write(tmp_path / "j.dcm", PX.astype(np.uint8), ts=JPEGBaseline8Bit)
    for force in (False, True):
        with pytest.raises(ValueError, match=r"1\.2\.840\.10008\.1\.2\.4\.50"):
            native.read_dicom(jpeg.read_bytes(), force=force)
    junk = bytes(range(256)) * 3
    for data in (junk, b"DICM", b""):
        with pytest.raises(ValueError):
            native.read_dicom(data, force=True)
    with pytest.raises(TypeError, match="path or a bytes-like"):
        native.read_dicom(12)
    with pytest.raises(ValueError, match="series directory"):
        native.read_dicom(str(tmp_path), force=True)
