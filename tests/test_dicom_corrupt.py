"""DICOM inputs that lost data must raise naming the file, never return a shorter series."""

import os

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")
pydicom = pytest.importorskip("pydicom")

from spectramr_io.testing.dicom import write, write_series


def _renamed(folder, name_of):
    """The series with file `k` renamed `name_of(k)`, and its last file in slice order."""
    files = sorted(folder.iterdir())
    for k, f in enumerate(files):
        f.rename(folder / name_of(k))
    return max(folder.iterdir(), key=lambda f: int(pydicom.dcmread(f).InstanceNumber))


NAMES = {
    "dcm": lambda k: f"s{k}.dcm",
    "upper_ima": lambda k: f"S{k}.IMA",
    "no_extension": lambda k: f"IM{k:04d}",
    "uid": lambda k: f"1.2.840.99.{k + 1}",
}


@pytest.mark.parametrize("size", [0, 1, 131])
@pytest.mark.parametrize("names", NAMES)
def test_a_short_end_slice_raises_naming_it(tmp_path, names, size):
    folder = write_series(tmp_path / "s", n=4)
    last = _renamed(folder, NAMES[names])
    assert native.read_dicom(str(folder))[0].shape[0] == 4
    last.write_bytes(last.read_bytes()[:size])
    with pytest.raises(ValueError, match=rf"{last.name}: {size} bytes"):
        native.read_dicom(str(folder))


@pytest.mark.parametrize("names", NAMES)
def test_a_zero_filled_end_slice_raises_naming_it(tmp_path, names):
    folder = write_series(tmp_path / "s", n=4)
    last = _renamed(folder, NAMES[names])
    last.write_bytes(bytes(last.stat().st_size))
    with pytest.raises(ValueError, match=rf"{last.name}: \d+ bytes without the DICM marker"):
        native.read_dicom(str(folder))


@pytest.mark.parametrize("name", ["DICOMDIR", "dicomdir"])
def test_a_real_dicomdir_beside_the_slices_is_ignored(tmp_path, name):
    folder = write_series(tmp_path / "s", n=3)
    want = native.read_dicom(str(folder))[0]
    index = pydicom.dcmread(sorted(folder.iterdir())[0])
    for keyword in ("PixelData", "BitsAllocated", "Rows", "Columns"):
        delattr(index, keyword)
    index.save_as(folder / name)
    np.testing.assert_array_equal(native.read_dicom(str(folder))[0], want)


def test_a_slice_cut_inside_its_header_raises(tmp_path):
    folder = write_series(tmp_path / "s", n=4)
    last = _renamed(folder, NAMES["dcm"])
    last.write_bytes(last.read_bytes()[:400])
    with pytest.raises((ValueError, OSError), match=last.name):
        native.read_dicom(str(folder))


def test_a_dangling_link_raises_naming_it(tmp_path):
    folder = write_series(tmp_path / "s", n=4)
    last = _renamed(folder, NAMES["dcm"])
    away = tmp_path / "away.dcm"
    last.rename(away)
    last.symlink_to(away)
    assert native.read_dicom(str(folder))[0].shape[0] == 4
    away.unlink()
    with pytest.raises((ValueError, OSError), match=last.name):
        native.read_dicom(str(folder))


@pytest.mark.parametrize("names", NAMES)
def test_other_files_beside_the_slices_are_ignored(tmp_path, names):
    folder = write_series(tmp_path / "s", n=3)
    _renamed(folder, NAMES[names])
    want = native.read_dicom(str(folder))[0]
    for name in ("DICOMDIR", "notes.txt", "meta.json", "README", ".complete", "_SUCCESS", "1.txt"):
        (folder / name).write_bytes(b"")
        (folder / f"long_{name}").write_bytes(b"x" * 500)
    (folder / "sub").mkdir()
    os.mkfifo(folder / "pipe")
    got = native.read_dicom(str(folder))[0]
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("value", [2, 65535])
def test_undefined_pixel_representation_raises(tmp_path, value):
    f = write(tmp_path / "a.dcm", np.full((4, 4), 40000, np.uint16))
    d = pydicom.dcmread(f)
    d.PixelRepresentation = value
    d.save_as(f)
    with pytest.raises(ValueError, match=rf"PixelRepresentation {value}"):
        native.read_dicom(str(f))
