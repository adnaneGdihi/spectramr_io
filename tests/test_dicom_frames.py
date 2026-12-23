"""Stored samples by route: PixelData last (read at its offset) or followed by another element
(read through the parser), whole or a few frames, and 8-bit samples in big-endian OW words."""

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
pydicom = pytest.importorskip("pydicom")

from pydicom.uid import ExplicitVRBigEndian, ExplicitVRLittleEndian, ImplicitVRLittleEndian
from spectramr_io.testing.dicom import write

SYNTAXES = [ImplicitVRLittleEndian, ExplicitVRLittleEndian, ExplicitVRBigEndian]
INDEXES = [(), (1,), (-1,), (slice(1, 3),), (slice(None, None, -2),), (2, slice(1, 2), slice(None))]


def _file(path, px, ts, *, vr="OW", tail=False):
    """`px` (frames, rows, cols) in `path`; `tail` puts an element after PixelData."""
    big = ts == ExplicitVRBigEndian
    write(path, px[0], ts=ts)
    d = pydicom.dcmread(path)
    d.NumberOfFrames = len(px)
    raw = px.astype(px.dtype.newbyteorder(">" if big else "<")).tobytes()
    raw += b"\0" * (len(raw) % 2)
    if vr == "OW" and big and px.itemsize == 1:
        raw = np.frombuffer(raw, np.uint16).byteswap().tobytes()
    d["PixelData"] = pydicom.DataElement(0x7FE00010, vr, raw)
    if tail:
        d.add_new(0xFFFCFFFC, "OB", b"\0\0")
    d.save_as(path, implicit_vr=ts == ImplicitVRLittleEndian, little_endian=not big)
    return path


def _pixels(shape, dtype):
    n = int(np.prod(shape))
    return (np.arange(n) * 7 + 1).astype(dtype).reshape(shape)


@pytest.mark.parametrize("tail", [False, True], ids=["offset", "parser"])
@pytest.mark.parametrize("shape", [(3, 4, 6), (3, 3, 5), (4, 3, 3)], ids=str)
@pytest.mark.parametrize("dtype", [np.uint8, np.int8])
@pytest.mark.parametrize("vr", ["OW", "OB"])
def test_eight_bit_big_endian_samples_are_in_order(tmp_path, vr, dtype, shape, tail):
    px = _pixels(shape, dtype)
    f = _file(tmp_path / "a.dcm", px, ExplicitVRBigEndian, vr=vr, tail=tail)
    np.testing.assert_array_equal(pydicom.dcmread(f).pixel_array, px)
    for index in INDEXES:
        got = native.read_dicom(str(f), index)[0]
        assert got.dtype == dtype
        np.testing.assert_array_equal(got, px[index], err_msg=str(index))


@pytest.mark.parametrize("ts", SYNTAXES)
@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.uint32])
@pytest.mark.parametrize("shape", [(5, 4, 6), (5, 3, 3)], ids=str)
def test_picked_frames_equal_the_full_read_on_both_routes(tmp_path, ts, dtype, shape):
    px = _pixels(shape, dtype)
    for tail in (False, True):
        f = _file(tmp_path / f"{tail}.dcm", px, ts, tail=tail)
        for index in INDEXES:
            for src in (str(f), f.read_bytes()):
                got = native.read_dicom(src, index)[0]
                np.testing.assert_array_equal(got, px[index], err_msg=f"{index} tail={tail}")


def _rchar():
    with open("/proc/self/io") as fh:
        return int(next(v.split()[1] for v in fh if v.startswith("rchar")))


def test_one_frame_does_not_read_the_others(tmp_path):
    px = _pixels((64, 128, 128), np.uint16)
    f = _file(tmp_path / "a.dcm", px, ExplicitVRLittleEndian)
    native.read_dicom(str(f), (3,))
    before = _rchar()
    got = native.read_dicom(str(f), (3,))[0]
    read = _rchar() - before
    np.testing.assert_array_equal(got, px[3])
    assert read < 4 * px[3].nbytes, f"{read} bytes read for a {px[3].nbytes}-byte frame"
