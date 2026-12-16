"""``dicom_elements`` (``core/dicom_elements.rs``) through ``headers.read_dicom_elements`` against pydicom.

The elements the header-only call sites read (acquisition parameters, geometry, identity) are
compared with ``pydicom.dcmread(stop_before_pixels=True)`` converted to plain values, for
explicit and implicit VR little endian and explicit big endian; no pixel is read.
"""

import numpy as np
import pytest
from _dicom_oracle import ds, write
from pydicom.uid import ExplicitVRBigEndian, ExplicitVRLittleEndian, ImplicitVRLittleEndian

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

from spectramr.data.readers import headers, reader_backend  # noqa: E402

NAMES = [
    "MagneticFieldStrength",
    "PixelSpacing",
    "Rows",
    "Columns",
    "RepetitionTime",
    "EchoTime",
    "InversionTime",
    "FlipAngle",
    "Manufacturer",
    "InstanceNumber",
    "SliceLocation",
    "SliceThickness",
    "Modality",
    "PatientID",
    "StudyDescription",
    "SeriesDescription",
    "(0018,0081)",
    "(0018,0087)",
    "PatientName",
    "AcquisitionDate",
]

TAGS = {
    "MagneticFieldStrength": ds(2.89362),
    "PixelSpacing": [ds(0.9375), ds(0.8)],
    "RepetitionTime": ds(2000.0),
    "EchoTime": "14.2 ",
    "FlipAngle": ds(90),
    "Manufacturer": "SIEMENS ",
    "InstanceNumber": 7,
    "SliceLocation": ds(-12.5),
    "SliceThickness": ds(3),
    "Modality": "MR",
    "PatientID": "anon01",
    "SeriesDescription": "t2_tse_tra",
    "StudyDescription": "",
    "PatientName": "Doe^Jane",
    "AcquisitionDate": "20240131",
}


def _both(monkeypatch, p, names):
    monkeypatch.setattr(reader_backend, "READER_BACKEND", "native")
    got = headers.read_dicom_elements(p, names)
    monkeypatch.setattr(reader_backend, "READER_BACKEND", "python")
    return got, headers.read_dicom_elements(p, names)


@pytest.mark.parametrize(
    "ts", [ExplicitVRLittleEndian, ImplicitVRLittleEndian, ExplicitVRBigEndian]
)
def test_elements_equal_pydicom(tmp_path, monkeypatch, ts) -> None:
    p = tmp_path / "a.dcm"
    write(p, np.arange(12, dtype="<u2").reshape(3, 4), ts=ts, **TAGS)
    got, want = _both(monkeypatch, p, NAMES)
    assert list(got) == NAMES
    for k in NAMES:
        assert type(got[k]) is type(want[k]) and got[k] == want[k], k
    assert got["InversionTime"] is None and got["StudyDescription"] is None
    assert got["(0018,0081)"] == got["EchoTime"] == 14.2


def test_pixel_data_is_never_parsed(tmp_path) -> None:
    """The file ends in the middle of PixelData: the header still reads."""
    p = tmp_path / "a.dcm"
    write(p, np.arange(4096, dtype="<u2").reshape(64, 64), **TAGS)
    p.write_bytes(p.read_bytes()[:-4000])
    assert native.dicom_elements(str(p), ["Rows", "EchoTime"]) == {"Rows": 64, "EchoTime": 14.2}


def test_refusals_name_themselves(tmp_path) -> None:
    from pydicom.dataset import Dataset
    from pydicom.sequence import Sequence

    p = tmp_path / "a.dcm"
    write(p, np.zeros((2, 2), "<u2"), ReferencedImageSequence=Sequence([Dataset()]), **TAGS)
    with pytest.raises(KeyError, match="unknown DICOM keyword"):
        native.dicom_elements(str(p), ["NotAKeyword"])
    with pytest.raises(NotImplementedError, match="sequence"):
        native.dicom_elements(str(p), ["ReferencedImageSequence"])
    assert native.dicom_elements(str(p), ["PixelData"]) == {"PixelData": None}
    raw = tmp_path / "raw.dcm"
    raw.write_bytes(p.read_bytes()[132:])  # no preamble: refused unless force=True (test_dicom_elements_force.py)
    with pytest.raises(ValueError, match="no DICM magic"):
        native.dicom_elements(str(raw), ["Rows"])


def test_a_non_numeric_ds_raises_by_name(tmp_path) -> None:
    p = tmp_path / "a.dcm"
    write(p, np.zeros((2, 2), "<u2"), **TAGS)
    p.write_bytes(p.read_bytes().replace(b"14.2", b"n/a "))  # pydicom refuses to write it
    with pytest.raises(ValueError, match="EchoTime"):
        native.dicom_elements(str(p), ["EchoTime"])


@pytest.mark.parametrize("cut", [100, 140, 300])
def test_truncated_headers_raise(tmp_path, cut) -> None:
    p = tmp_path / "a.dcm"
    write(p, np.zeros((2, 2), "<u2"), **TAGS)
    p.write_bytes(p.read_bytes()[:cut])
    with pytest.raises(ValueError):
        native.dicom_elements(str(p), ["Rows"])
