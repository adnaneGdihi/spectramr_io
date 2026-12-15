"""The shared DICOM series fixture behind ``profile/dicom_read.py`` and ``dicom_vs_pydicom.py``."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "profile"))
import _dicom_fixture as fx

pydicom = pytest.importorskip("pydicom")

READ_OPTS = [
    (np.int16, True, {"shuffle": True, "sop_class": fx.CT_SOP}),
    (np.uint16, False, {"shuffle": True, "sop_class": fx.CT_SOP}),
]


def _read(folder):
    files = sorted(folder.iterdir())
    return files, [pydicom.dcmread(f) for f in files]


@pytest.mark.parametrize("dtype,rescale,opts", READ_OPTS)
def test_dicom_read_options(tmp_path, dtype, rescale, opts):
    files, dss = _read(fx.write_series(tmp_path / "s", dtype, rescale, **opts))
    assert len(files) == fx.N_SLICES
    assert dss[0].file_meta.MediaStorageSOPClassUID == fx.CT_SOP
    assert dss[0].pixel_array.dtype == np.dtype(dtype)
    assert hasattr(dss[0], "RescaleIntercept") is rescale
    assert [int(d.InstanceNumber) for d in dss] == list(range(1, fx.N_SLICES + 1))


def test_shuffle_changes_pixels_not_headers(tmp_path):
    _, a = _read(fx.write_series(tmp_path / "a"))
    _, b = _read(fx.write_series(tmp_path / "b", shuffle=True))
    assert not np.array_equal(a[0].pixel_array, b[0].pixel_array)
    assert [d.ImagePositionPatient[2] for d in a] == [d.ImagePositionPatient[2] for d in b]


def test_vs_pydicom_defaults(tmp_path):
    _, dss = _read(fx.write_series(tmp_path / "s"))
    assert len(dss) == fx.N_SLICES
    assert dss[0].file_meta.MediaStorageSOPClassUID == fx.MR_SOP
    assert dss[0].pixel_array.dtype == np.uint16 and dss[0].PixelRepresentation == 0
    assert not hasattr(dss[0], "RescaleSlope")
