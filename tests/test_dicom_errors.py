"""Rust DICOM reader: errors it must raise, and planted violations the comparison must catch."""

import numpy as np
import pytest
from _dicom_oracle import (
    JPEGBaseline8Bit,
    assert_same,
    check_world,
    facade,
    native_read,
    pydicom,
    sources,
)
from spectramr_io.testing.dicom import ds, stack, write, write_series


def test_order_differs_from_the_library_reader(tmp_path):
    """InstanceNumber against the slice normal: the library reader stacks by InstanceNumber and
    places the volume wrongly; the native reader stacks along the normal and places it right."""
    folder = stack(tmp_path / "s", n=5, instances=[5, 4, 3, 2, 1])
    arr, attrs = native_read(folder)
    ref, ref_attrs = facade(folder)
    srcs = sources(folder)
    check_world(arr, attrs["affine"], srcs)
    np.testing.assert_array_equal(arr, ref[::-1])
    with pytest.raises(AssertionError, match="misplaces voxels"):
        check_world(ref, ref_attrs["affine"], srcs)
    # Without InstanceNumber the library reader refuses; positions alone order the series.
    for f in folder.iterdir():
        d = pydicom.dcmread(f)
        del d.InstanceNumber
        d.save_as(f)
    arr, attrs = native_read(folder)
    check_world(arr, attrs["affine"], srcs)
    with pytest.raises(ValueError, match="InstanceNumber missing on"):
        facade(folder)


def _plain_series(folder, instances):
    folder.mkdir()
    for k, i in enumerate(instances):
        write(folder / f"{k}.dcm", np.full((4, 4), k, np.int16), instance=i)
    return folder


def test_without_positions_instance_number_orders_and_must_be_unique(tmp_path):
    folder = _plain_series(tmp_path / "p", [3, 1, 2])
    arr, attrs = native_read(folder)
    assert arr[:, 0, 0].tolist() == [1, 2, 0] and attrs["affine"] is None
    dup = _plain_series(tmp_path / "d", [1, 2, 2])
    with pytest.raises(ValueError, match="share InstanceNumber 2"):
        native_read(dup)
    with pytest.raises(ValueError, match="duplicate InstanceNumber"):
        facade(dup)
    gap = _plain_series(tmp_path / "m", [1, None])
    with pytest.raises(ValueError, match=r"InstanceNumber missing on .*1.dcm"):
        native_read(gap)
    (tmp_path / "empty").mkdir()
    for reader in (native_read, facade):
        with pytest.raises(ValueError, match="no DICOM file"):
            reader(tmp_path / "empty")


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
    return native_read(folder), facade(folder), folder


def _plant_swap(arr, attrs):
    return arr[[1, 0, *range(2, len(arr))]], attrs


def _plant_affine_shift(arr, attrs):
    a = attrs["affine"].copy()
    a[0, 3] += 2e-6  # just over the 1e-6 mm tolerance
    return arr, {**attrs, "affine": a}


def _plant_slice_axis_flipped(arr, attrs):
    a = attrs["affine"].copy()
    a[:3, 2] *= -1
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


def _plant_frame_dropped(arr, attrs):
    return arr, {k: v for k, v in attrs.items() if k != "frame"}


@pytest.mark.parametrize(
    "plant",
    [
        _plant_swap,
        _plant_affine_shift,
        _plant_slice_axis_flipped,
        _plant_float32,
        _plant_rescale_dropped,
        _plant_one_ulp_pixel,
        _plant_spacing,
        _plant_frame_dropped,
    ],
)
def test_planted_violation_fails_the_comparison(ct, plant):
    (arr, attrs), (ref, ref_attrs), folder = ct
    assert_same(arr, attrs, ref, ref_attrs, folder)  # the unplanted output passes
    with pytest.raises((AssertionError, KeyError)):
        assert_same(*plant(arr, attrs), ref, ref_attrs, folder)
