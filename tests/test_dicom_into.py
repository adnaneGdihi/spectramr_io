"""`read_dicom_into` takes what `read_dicom` takes (a path or a buffer, `force`) and equals it."""

import numpy as np
import pytest
from _dicom_oracle import (
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    JPEGBaseline8Bit,
    _bare,
    native,
)
from spectramr_io.testing.dicom import write

PX = np.arange(-6, 6, dtype=np.int16).reshape(3, 4) * 311


def _file(tmp_path, ts=ExplicitVRLittleEndian):
    return write(tmp_path / "a.dcm", PX, ts=ts, instance=1)


def _into_equals_return(src, **kw):
    """`read_dicom_into(src, out, ...)` fills `out` and returns the attrs `read_dicom` returns."""
    want, want_attrs = native.read_dicom(src, **kw)
    out = np.empty_like(want)
    attrs = native.read_dicom_into(src, out, **kw)
    assert out.dtype == want.dtype
    np.testing.assert_array_equal(out, want)
    assert attrs.keys() == want_attrs.keys()
    for k in attrs:
        np.testing.assert_array_equal(attrs[k], want_attrs[k], err_msg=k)
    return out


@pytest.mark.parametrize("wrap", [str, bytes, bytearray, memoryview])
@pytest.mark.parametrize("ts", [ExplicitVRLittleEndian, ImplicitVRLittleEndian])
@pytest.mark.parametrize("force", [False, True])
def test_into_equals_return_for_a_path_and_every_buffer(tmp_path, wrap, ts, force):
    path = _file(tmp_path, ts)
    src = str(path) if wrap is str else wrap(path.read_bytes())
    np.testing.assert_array_equal(_into_equals_return(src, force=force), PX)


def test_a_pathlike_is_a_path(tmp_path):
    np.testing.assert_array_equal(_into_equals_return(_file(tmp_path)), PX)


@pytest.mark.parametrize("kw", [{"selector": (slice(1, None), 2)}, {"float_dtype": "float32"}])
def test_selector_and_float_dtype_apply_to_a_buffer(tmp_path, kw):
    path = _file(tmp_path)
    _into_equals_return(path.read_bytes(), **kw)
    _into_equals_return(str(path), **kw)


@pytest.mark.parametrize("cut", [128, 132])
def test_force_reads_a_stream_without_the_preamble_from_a_buffer_and_a_path(tmp_path, cut):
    data = _file(tmp_path).read_bytes()[cut:]
    cut_path = tmp_path / "cut.dcm"
    cut_path.write_bytes(data)
    out = np.empty_like(PX)
    for src in (data, cut_path):
        with pytest.raises(ValueError, match="DICM"):
            native.read_dicom_into(src, out)
        np.testing.assert_array_equal(_into_equals_return(src, force=True), PX)


@pytest.mark.parametrize("implicit", [True, False])
def test_force_reads_a_bare_data_set_from_a_buffer_and_a_path(tmp_path, implicit):
    ts = ImplicitVRLittleEndian if implicit else ExplicitVRLittleEndian
    data = _bare(_file(tmp_path, ts), implicit)
    bare_path = tmp_path / "bare.dcm"
    bare_path.write_bytes(data)
    for src in (data, bare_path):
        np.testing.assert_array_equal(_into_equals_return(src, force=True), PX)


def test_refusals_are_read_dicoms(tmp_path):
    out = np.empty_like(PX)
    jpeg = write(tmp_path / "j.dcm", PX.astype(np.uint8), ts=JPEGBaseline8Bit)
    for force in (False, True):
        with pytest.raises(ValueError, match=r"1\.2\.840\.10008\.1\.2\.4\.50"):
            native.read_dicom_into(jpeg.read_bytes(), out, force=force)
    for data in (bytes(range(256)) * 3, b"DICM", b""):
        with pytest.raises(ValueError):
            native.read_dicom_into(data, out, force=True)
    with pytest.raises(TypeError, match="path or a bytes-like buffer, not int"):
        native.read_dicom_into(12, out)
    with pytest.raises(ValueError, match="series directory"):
        native.read_dicom_into(str(tmp_path), out, force=True)


def test_out_must_have_the_selections_shape_and_dtype(tmp_path):
    data = _file(tmp_path).read_bytes()
    with pytest.raises(ValueError, match="shape"):
        native.read_dicom_into(data, np.empty((4, 3), np.int16))
    with pytest.raises(ValueError, match="dtype"):
        native.read_dicom_into(data, np.empty(PX.shape, np.float32))
