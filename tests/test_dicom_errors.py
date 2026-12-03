"""Rust DICOM reader: errors it must raise, and planted violations the comparison must catch."""

import numpy as np
import pytest
from _dicom_oracle import (
    JPEGBaseline8Bit,
    assert_same,
    ds,
    facade,
    native_read,
    pydicom,
    write,
    write_series,
)


def _remove_instance_number(folder):
    victim = sorted(folder.iterdir())[2]
    d = pydicom.dcmread(victim)
    del d.InstanceNumber
    d.save_as(victim)
    return victim.name


def test_missing_instance_number_raises_in_both(tmp_path):
    folder = write_series(tmp_path / "s")
    name = _remove_instance_number(folder)
    for reader in (native_read, facade):
        with pytest.raises(ValueError, match=f"InstanceNumber missing on .*{name}"):
            reader(folder)


def test_duplicate_instance_number_and_empty_folder_raise(tmp_path):
    folder = write_series(tmp_path / "s", n=3)
    write(folder / "zz.dcm", np.zeros((12, 10), np.int16), instance=2)
    (tmp_path / "empty").mkdir()
    for path, msg in [(folder, "duplicate InstanceNumber"), (tmp_path / "empty", "no DICOM file")]:
        for reader in (native_read, facade):
            with pytest.raises(ValueError, match=msg):
                reader(path)


# 256 x 256 declares more pixel bytes than the compressed file holds, as a real JPEG does.
@pytest.mark.parametrize("shape", [(8, 8), (256, 256)])
def test_compressed_syntax_raises_naming_the_uid(tmp_path, shape):
    f = write(tmp_path / "j.dcm", np.zeros(shape, np.uint8), ts=JPEGBaseline8Bit)
    with pytest.raises(ValueError, match=rf"{JPEGBaseline8Bit}.*compressed"):
        native_read(f)


def test_truncated_pixel_data_names_the_file(tmp_path):
    folder = write_series(tmp_path / "s", n=4)
    victim = sorted(folder.iterdir())[1]
    d = pydicom.dcmread(victim)
    d.PixelData = d.PixelData[:20]
    d.save_as(victim)
    with pytest.raises(ValueError, match=rf"{victim.name}: PixelData holds 20 bytes"):
        native_read(folder)


@pytest.mark.parametrize(
    ("index", "exc"),
    [
        ((8,), IndexError),
        ((0, 0, 0, 0), IndexError),
        ((Ellipsis,), ValueError),
        ((True,), TypeError),
        ((1.5,), TypeError),
        ((slice(None, None, 0),), ValueError),
    ],
    ids=str,
)
def test_bad_selectors_raise(tmp_path, index, exc):
    folder = write_series(tmp_path / "s")
    with pytest.raises(exc):
        native_read(folder, index)


# Planted violations: each wrong output must turn the comparison red.
@pytest.fixture
def ct(tmp_path):
    folder = write_series(
        tmp_path / "ct", RescaleSlope=ds(0.5), RescaleIntercept=ds(-1024), oblique=True
    )
    return native_read(folder), facade(folder)


def _plant_swap(arr, attrs):
    return arr[[1, 0, *range(2, len(arr))]], attrs


def _plant_affine_ulp(arr, attrs):
    a = attrs["affine"].copy()
    a[0, 0] = np.nextafter(a[0, 0], np.inf)
    return arr, {**attrs, "affine": a}


def _plant_float32(arr, attrs):
    return arr.astype(np.float32), attrs


def _plant_rescale_dropped(arr, attrs):
    return ((arr + 1024) / 0.5).astype(np.int16), attrs


def _plant_one_ulp_pixel(arr, attrs):
    out = arr.copy()
    out.flat[17] = np.nextafter(out.flat[17], np.inf)
    return out, attrs


def _plant_spacing(arr, attrs):
    return arr, {**attrs, "spacing": (*attrs["spacing"][:2], None)}


@pytest.mark.parametrize(
    "plant",
    [
        _plant_swap,
        _plant_affine_ulp,
        _plant_float32,
        _plant_rescale_dropped,
        _plant_one_ulp_pixel,
        _plant_spacing,
    ],
)
def test_planted_violation_fails_the_comparison(ct, plant):
    (arr, attrs), (ref, ref_attrs) = ct
    assert_same(arr, attrs, ref, ref_attrs)  # the unplanted output passes
    with pytest.raises(AssertionError):
        assert_same(*plant(arr, attrs), ref, ref_attrs)
