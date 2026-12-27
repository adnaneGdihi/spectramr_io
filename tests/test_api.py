"""The documented entry points: format detection, ``load`` against numpy/nibabel, ``save`` round trips."""

import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io")
api = pytest.importorskip("spectramr_io.api")


def test_every_listed_reader_exists_in_the_core():
    for fn, _key in api._READERS.values():
        assert callable(getattr(sio._native, fn)), fn
    for name in ("write_npy", "write_npz", "write_nifti"):
        assert callable(getattr(sio._native, name)), name


def test_names_are_reachable_from_the_package_root():
    assert sio.load is api.load and sio.save is api.save and sio.Volume is api.Volume
    assert {"load", "save"} <= set(dir(sio))


@pytest.mark.parametrize(
    ("name", "fmt"),
    [
        ("a.NII.GZ", "nifti"),
        ("a.nii", "nifti"),
        ("a.npz", "npy"),
        ("a.h5", "hdf5"),
        ("a.mha", "metaimage"),
        ("a.gipl.gz", "gipl"),
        ("a.dat", "twix"),
        ("scan/5/fid", "bruker"),
        ("scan/5/rawdata.job0", "bruker"),
        ("scan/5/pdata/1/2dseq", "bruker_2dseq"),
        ("raw_007.LIST", "philips"),
        ("a.data", "philips"),
        ("a.PAR", "parrec"),
        ("P12345.7", "ge"),
    ],
)
def test_detect_format(name, fmt):
    assert api.detect_format(name) == fmt


def test_a_directory_is_a_dicom_series(tmp_path):
    assert api.detect_format(tmp_path) == "dicom"


def test_an_unknown_suffix_raises_instead_of_guessing():
    with pytest.raises(ValueError, match="cannot tell the format"):
        api.detect_format("scan.xyz")
    with pytest.raises(ValueError, match="cannot tell the format"):
        api.load("scan.xyz")
    with pytest.raises(ValueError, match="unknown format"):
        api.load("scan.npy", format="bogus")
    with pytest.raises(ValueError, match="cannot write format"):
        api.save("scan.npy", np.zeros(2), format="bogus")


def test_npy_round_trip_and_volume_unpacks_like_the_core(tmp_path):
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    path = tmp_path / "a.npy"
    api.save(path, a)
    vol = api.load(path)
    array, attrs = vol
    assert vol.array is array and vol.attrs is attrs
    assert array.dtype == a.dtype and np.array_equal(array, a)
    assert attrs["source_format"] == "npy"


def test_selector_reads_a_slice(tmp_path):
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    np.save(tmp_path / "a.npy", a)
    assert np.array_equal(api.load(tmp_path / "a.npy", selector=1).array, a[1])


def test_npz_member_by_key(tmp_path):
    arrays = {"x": np.arange(6, dtype=np.int16), "y": np.ones((2, 2), dtype=np.float64)}
    api.save(tmp_path / "a.npz", arrays)
    assert np.array_equal(api.load(tmp_path / "a.npz", key="y").array, arrays["y"])


def test_key_on_a_format_without_members_raises(tmp_path):
    api.save(tmp_path / "a.nii", np.zeros((2, 2, 2), np.float32), affine=np.eye(4))
    with pytest.raises(ValueError, match="no members"):
        api.load(tmp_path / "a.nii", key="x")


def test_nifti_round_trip_matches_nibabel(tmp_path):
    nib = pytest.importorskip("nibabel")
    a = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    api.save(tmp_path / "a.nii.gz", a, affine=np.eye(4))
    assert np.array_equal(np.asarray(nib.load(tmp_path / "a.nii.gz").dataobj), a)
    assert np.array_equal(api.load(tmp_path / "a.nii.gz").array, a)


def test_nifti_without_affine_and_npz_without_mapping_raise(tmp_path):
    with pytest.raises(ValueError, match="affine"):
        api.save(tmp_path / "a.nii", np.zeros((2, 2, 2), np.float32))
    with pytest.raises(TypeError, match="mapping"):
        api.save(tmp_path / "a.npz", np.zeros(2))


def test_png_round_trip(tmp_path):
    a = (np.arange(64, dtype=np.uint8) * 3).reshape(8, 8)
    api.save(tmp_path / "a.png", a)
    assert np.array_equal(np.squeeze(api.load(tmp_path / "a.png").array), a)


def test_nii_gz_is_really_gzipped_and_a_level_on_plain_nii_raises(tmp_path):
    a = np.zeros((2, 2, 2), np.float32)
    api.save(tmp_path / "a.nii.gz", a, affine=np.eye(4))
    assert (tmp_path / "a.nii.gz").read_bytes()[:2] == b"\x1f\x8b"
    api.save(tmp_path / "a.nii", a, affine=np.eye(4))
    assert (tmp_path / "a.nii").read_bytes()[:2] != b"\x1f\x8b"
    with pytest.raises(ValueError, match="contradicts the suffix"):
        api.save(tmp_path / "b.nii", a, affine=np.eye(4), gzip_level=3)
