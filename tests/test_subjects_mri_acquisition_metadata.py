"""``LoadAcquisitionMetadata`` from ``sio``."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from _mri_physics import alone_and_in_compose, rand, sio, subject, torch
from spectramr_io.subjects.mri.acquisition_metadata import PUBLISHED_FIELDS
from spectramr_io.subjects.mri.acquisition_readers import FieldStatus, MissingAcquisitionMetadata

VALUES = {"TE": 5.0, "TR": 1500.0, "TI": 100.0, "FA": 90.0, "B0": 3.0}
HEADER = """<?xml version="1.0"?>
<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">
<acquisitionSystemInformation><systemFieldStrength_T>0.3</systemFieldStrength_T>
</acquisitionSystemInformation>
<experimentalConditions><H1resonanceFrequency_Hz>12700000</H1resonanceFrequency_Hz>
</experimentalConditions>
<encoding><encodedSpace><matrixSize><x>4</x><y>4</y><z>1</z></matrixSize>
<fieldOfView_mm><x>4</x><y>4</y><z>1</z></fieldOfView_mm></encodedSpace>
<reconSpace><matrixSize><x>4</x><y>4</y><z>1</z></matrixSize>
<fieldOfView_mm><x>4</x><y>4</y><z>1</z></fieldOfView_mm></reconSpace>
<encodingLimits/><trajectory>cartesian</trajectory></encoding>
<sequenceParameters><TR>500</TR><TE>18.4</TE><TE>40</TE><flipAngle_deg>70</flipAngle_deg>
</sequenceParameters></ismrmrdHeader>"""


def _subject(path, **entries):
    return subject(input=rand(1, 4, 4, 1), source_path=str(path), **entries)


def _bids(tmp_path):
    (tmp_path / "s.json").write_text(
        json.dumps(
            {"EchoTime": 0.005, "RepetitionTime": 1.5, "InversionTime": 0.1, "FlipAngle": 90,
             "MagneticFieldStrength": 3}
        )
    )  # fmt: skip
    return tmp_path / "s.nii.gz"


def test_a_bids_sidecar_in_ms(tmp_path):
    path = _bids(tmp_path)
    stage = sio.LoadAcquisitionMetadata(fields=PUBLISHED_FIELDS, publish_params=True)
    out = alone_and_in_compose(stage, lambda: _subject(path))
    assert out["acquisition_metadata"] == pytest.approx(VALUES)
    assert set(out["acquisition_metadata_status"].values()) == {FieldStatus.MEASURED}
    want = torch.tensor([1500.0, 5.0, 100.0, math.pi / 2, 3.0])
    torch.testing.assert_close(out["acquisition_params"], want)


def test_hdf5_attributes(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "s.h5", "w") as f:
        f.attrs.update({"TE": 5.0, "B0": np.float32(3), "TR": "long"})
    stage = sio.LoadAcquisitionMetadata("h5_attrs", ("TE", "B0", "TR"), {"TR": 9.0})
    out = stage(_subject(tmp_path / "s.h5"))
    assert out["acquisition_metadata"] == {"TE": 5.0, "B0": 3.0, "TR": 9.0}
    assert out["acquisition_metadata_status"]["TR"] == FieldStatus.DEFAULT


def test_an_ismrmrd_header_gives_the_first_echo(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "s.h5", "w") as f:
        f["ismrmrd_header"] = HEADER
    stage = sio.LoadAcquisitionMetadata("ismrmrd_header", ("TE", "TR", "FA", "B0"))
    out = stage(_subject(tmp_path / "s.h5"))["acquisition_metadata"]
    assert out == pytest.approx({"TE": 18.4, "TR": 500.0, "FA": 70.0, "B0": 0.3})


def test_dicom_elements(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileMetaDataset

    ds = pydicom.Dataset()
    ds.SOPClassUID, ds.SOPInstanceUID = "1.2.840.10008.5.1.4.1.1.4", "1.2.3"
    ds.EchoTime, ds.RepetitionTime, ds.FlipAngle = 5, 1500, 90
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
    ds.save_as(tmp_path / "s.dcm", enforce_file_format=True)
    stage = sio.LoadAcquisitionMetadata("dicom", ("TE", "TR", "FA"))
    out = stage(_subject(tmp_path / "s.dcm"))["acquisition_metadata"]
    assert out == {"TE": 5.0, "TR": 1500.0, "FA": 90.0}


def test_inline_values_are_defaults_and_own_values_are_measured():
    stage = sio.LoadAcquisitionMetadata("yaml_inline", ("TE", "b_value"), {"TE": 5.0})
    out = stage(subject(input=rand(1, 4, 4, 1), b_values=torch.tensor([0.0, 1000.0])))
    assert out["acquisition_metadata"] == {"TE": 5.0, "b_value": [0.0, 1000.0]}
    status = out["acquisition_metadata_status"]
    assert status == {"TE": FieldStatus.DEFAULT, "b_value": FieldStatus.MEASURED}


def test_a_missing_field_raises_or_is_nan(tmp_path):
    with pytest.raises(MissingAcquisitionMetadata, match="'TE' is missing for subject 's.nii.gz'"):
        sio.LoadAcquisitionMetadata()(_subject(tmp_path / "s.nii.gz"))
    loose = sio.LoadAcquisitionMetadata(strict=False)(_subject(tmp_path / "s.nii.gz"))
    assert math.isnan(loose["acquisition_metadata"]["TR"])
    assert loose["acquisition_metadata_status"]["TR"] == FieldStatus.MISSING
    with pytest.raises(MissingAcquisitionMetadata, match="non-finite"):
        sio.LoadAcquisitionMetadata(fields=PUBLISHED_FIELDS, strict=False, publish_params=True)(
            _subject(tmp_path / "s.nii.gz")
        )


def test_an_option_and_a_subject_without_a_file_are_refused():
    with pytest.raises(ValueError, match="Unknown acquisition metadata source: nrrd"):
        sio.LoadAcquisitionMetadata("nrrd")
    with pytest.raises(ValueError, match=r"missing \['B0', 'TI'\]"):
        sio.LoadAcquisitionMetadata(publish_params=True)
    with pytest.raises(MissingAcquisitionMetadata, match="carries no path"):
        sio.LoadAcquisitionMetadata()(subject(input=rand(1, 4, 4, 1)))
