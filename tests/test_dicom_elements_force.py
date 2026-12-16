"""``dicom_elements(..., force=True)``: pydicom's ``dcmread(force=True, stop_before_pixels=True)``.

A path or a buffer without the preamble, without ``DICM``, or without a file meta group (implicit
and explicit VR) reads equal to pydicom; the strict default still raises, and sequences and
binary VRs are refused with force too.
"""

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
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence

NAMES = [
    "Rows",
    "PixelSpacing",
    "RepetitionTime",
    "EchoTime",
    "Manufacturer",
    "InstanceNumber",
    "Modality",
    "PatientName",
    "InversionTime",
    "(0018,0087)",
]
TAGS = {
    "PixelSpacing": ["0.9375", "0.8"],
    "RepetitionTime": "2000.0",
    "EchoTime": "14.2 ",
    "Manufacturer": "SIEMENS ",
    "Modality": "MR",
    "PatientName": "Doe^Jane",
    "MagneticFieldStrength": "2.89362",
}


def _file(tmp_path, ts=ExplicitVRLittleEndian):
    return write(
        tmp_path / "a.dcm", np.arange(12, dtype="<u2").reshape(3, 4), ts=ts, instance=7, **TAGS
    )


def _bare(path, implicit):
    """The data set alone, as ``dcmread(force=True)`` reads a stream without preamble or meta."""
    buf = io.BytesIO()
    ds = pydicom.dcmread(path)
    ds.preamble = None
    ds.file_meta = FileMetaDataset()
    ds.save_as(buf, implicit_vr=implicit, little_endian=True, enforce_file_format=False)
    return buf.getvalue()


def _plain(v):
    if isinstance(v, (list, pydicom.multival.MultiValue)):
        return [_plain(x) for x in v]
    if v is None or v == "":
        return None
    if isinstance(v, pydicom.valuerep.DSfloat):
        return float(v)
    if isinstance(v, pydicom.valuerep.IS):
        return int(v)
    return str(v).strip() if isinstance(v, (str, pydicom.valuerep.PersonName)) else v


def _oracle(data, names):
    ds = pydicom.dcmread(io.BytesIO(data), force=True, stop_before_pixels=True)
    key = lambda n: int(n.strip("()").replace(",", ""), 16) if n.startswith("(") else n  # noqa: E731
    return {n: _plain(ds[key(n)].value) if key(n) in ds else None for n in names}


def _check(got, want):
    assert list(got) == list(want)
    for k in want:
        assert type(got[k]) is type(want[k]) and got[k] == want[k], k


def _dest(tmp_path, data, as_path):
    if not as_path:
        return data
    p = tmp_path / "cut.dcm"
    p.write_bytes(data)
    return str(p)


@pytest.mark.parametrize("as_path", [False, True])
@pytest.mark.parametrize("ts", [ExplicitVRLittleEndian, ImplicitVRLittleEndian])
@pytest.mark.parametrize("cut", [128, 132], ids=["no_preamble", "no_preamble_no_dicm"])
def test_stripped_framing_equals_pydicom(tmp_path, ts, cut, as_path):
    full = _file(tmp_path, ts).read_bytes()
    data = full[cut:]
    src = _dest(tmp_path, data, as_path)
    with pytest.raises(ValueError, match="DICM"):
        native.dicom_elements(src, NAMES)
    got = native.dicom_elements(src, NAMES, force=True)
    # pydicom cannot frame DICM at offset 0 (it drops Rows), so only the strict read is the truth there.
    if cut != 128:
        _check(got, _oracle(data, NAMES))
    _check(got, native.dicom_elements(_dest(tmp_path, full, as_path), NAMES))
    assert got["InversionTime"] is None and got["EchoTime"] == 14.2


@pytest.mark.parametrize("as_path", [False, True])
@pytest.mark.parametrize("implicit", [True, False])
def test_bare_data_set_equals_pydicom(tmp_path, implicit, as_path):
    ts = ImplicitVRLittleEndian if implicit else ExplicitVRLittleEndian
    full = _file(tmp_path, ts)
    data = _bare(full, implicit)
    src = _dest(tmp_path, data, as_path)
    with pytest.raises(ValueError):
        native.dicom_elements(src, NAMES)
    got = native.dicom_elements(src, NAMES, force=True)
    _check(got, _oracle(data, NAMES))
    _check(got, native.dicom_elements(str(full), NAMES))


def test_force_on_a_whole_file_and_buffer_types(tmp_path):
    path = _file(tmp_path)
    want = native.dicom_elements(str(path), NAMES)
    for wrap in (bytes, bytearray, memoryview):
        _check(native.dicom_elements(wrap(path.read_bytes()), NAMES), want)
        _check(native.dicom_elements(wrap(path.read_bytes()), NAMES, force=True), want)
    _check(native.dicom_elements(path, NAMES, force=True), want)


def test_header_of_a_compressed_buffer_reads(tmp_path):
    jpeg = write(tmp_path / "j.dcm", np.zeros((2, 2), np.uint8), ts=JPEGBaseline8Bit, **TAGS)
    for force in (False, True):
        got = native.dicom_elements(jpeg.read_bytes(), ["Rows", "EchoTime"], force=force)
        assert got == {"Rows": 2, "EchoTime": 14.2}


def test_refusals_hold_with_force(tmp_path):
    path = write(
        tmp_path / "s.dcm",
        np.zeros((2, 2), "<u2"),
        ReferencedImageSequence=Sequence([Dataset()]),
        **TAGS,
    )
    for data in (path.read_bytes(), path.read_bytes()[132:], _bare(path, False)):
        with pytest.raises(NotImplementedError, match="sequence"):
            native.dicom_elements(data, ["ReferencedImageSequence"], force=True)
        with pytest.raises(KeyError, match="unknown DICOM keyword"):
            native.dicom_elements(data, ["NotAKeyword"], force=True)
    junk = bytes(range(256)) * 3
    for data in (junk, b"DICM", b""):
        with pytest.raises(ValueError):
            native.dicom_elements(data, ["Rows"], force=True)
    with pytest.raises(TypeError, match="path or a bytes-like"):
        native.dicom_elements(12, ["Rows"])
    with pytest.raises(ValueError, match="series directory"):
        native.dicom_elements(str(tmp_path), ["Rows"], force=True)
