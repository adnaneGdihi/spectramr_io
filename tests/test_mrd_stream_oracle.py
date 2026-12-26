"""Against the ``ismrmrd`` package (the standard's Python implementation), where installed."""

import io
import struct

import numpy as np
import pytest
import spectramr_io.mrd_stream as mrd
from spectramr_io.mrd_stream import layout

ismrmrd = pytest.importorskip("ismrmrd")


def _theirs(obj):
    out = io.BytesIO()
    obj.serialize_into(out.write)
    return out.getvalue()


def _decode(ident, raw):
    return mrd.Decoder(io.BytesIO(struct.pack("<H", ident) + raw).read).read()


def test_acquisition_bytes_both_ways():
    rng = np.random.default_rng(0)
    data = (rng.standard_normal((3, 16)) + 1j * rng.standard_normal((3, 16))).astype(np.complex64)
    traj = rng.standard_normal((16, 2)).astype(np.float32)
    theirs = ismrmrd.Acquisition.from_array(data, traj)
    theirs.scan_counter, theirs.idx.slice, theirs.idx.kspace_encode_step_1 = 9, 2, 5
    theirs.position[:] = (1.0, 2.0, 3.0)
    theirs.user_float[7] = 4.5
    got = _decode(1008, _theirs(theirs))
    np.testing.assert_array_equal(got.data, data)
    np.testing.assert_array_equal(got.traj, traj)
    assert int(got.head["scan_counter"]) == 9 and int(got.head["idx"]["slice"]) == 2
    assert got.head["position"].tolist() == [1, 2, 3] and got.head["user_float"][7] == 4.5
    assert b"".join(mrd.encode(got))[2:] == _theirs(theirs)


def test_image_bytes_both_ways():
    data = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    meta = ismrmrd.Meta({"ImageProcessingHistory": "FFT"}).serialize()
    ours = mrd.image(data, meta, image_series_index=3, slice=1)
    theirs = ismrmrd.Image.deserialize_from(io.BytesIO(b"".join(mrd.encode(ours))[2:]).read)
    np.testing.assert_array_equal(theirs.data, data)
    assert theirs.meta["ImageProcessingHistory"] == "FFT" and theirs.image_series_index == 3
    assert list(theirs.matrix_size) == [5, 4, 3] and theirs.slice == 1
    back = _decode(1022, _theirs(theirs))
    np.testing.assert_array_equal(back.data, data)


def test_waveform_bytes_both_ways():
    data = np.arange(2 * 7, dtype=np.uint32).reshape(2, 7)
    theirs = ismrmrd.Waveform.from_array(data, waveform_id=3, time_stamp=11, sample_time_us=2.5)
    got = _decode(1026, _theirs(theirs))
    np.testing.assert_array_equal(got.data, data)
    assert int(got.head["waveform_id"]) == 3 and int(got.head["time_stamp"]) == 11
    again = ismrmrd.Waveform.deserialize_from(io.BytesIO(b"".join(mrd.encode(got))[2:]).read)
    np.testing.assert_array_equal(again.data, data)
    assert layout.WAVEFORM_DT.itemsize == len(_theirs(theirs)) - data.nbytes


def test_header_dtypes_are_the_ctypes_structures():
    import ctypes

    for dtype, struct_ in [
        (layout.ACQUISITION_DT, ismrmrd.AcquisitionHeader),
        (layout.IMAGE_DT, ismrmrd.ImageHeader),
    ]:
        assert dtype.itemsize == ctypes.sizeof(struct_)
        for name, _ in struct_._fields_:
            assert dtype.fields[name][1] == getattr(struct_, name).offset, name
