"""Rust DICOM reader vs the standard (PS3.3 C.7.6.2): slice order, slice axis, spacing and the
consistency checks. The oracle is per voxel (`_dicom_synth.check_world`); nibabel cross-checks."""

import os

import numpy as np
import pytest
from _dicom_oracle import check_world, native_read, pydicom, sources
from spectramr_io.testing.dicom import ds, rotation, stack, write


def test_two_files_with_instance_number_against_the_normal(tmp_path):
    """Defect 1: InstanceNumber 1 sits higher along row x col than InstanceNumber 2."""
    f = stack(tmp_path / "s", n=2, instances=[2, 1])
    arr, attrs = native_read(f)
    check_world(arr, attrs["affine"], sources(f))
    assert attrs["spacing"][2] == pytest.approx(2.5, abs=1e-9)


@pytest.mark.parametrize("oblique", [False, True])
def test_shuffled_instance_numbers_follow_positions(tmp_path, oblique):
    f = stack(tmp_path / "s", n=7, instances=[5, 2, 7, 1, 3, 6, 4], oblique=oblique)
    arr, attrs = native_read(f)
    check_world(arr, attrs["affine"], sources(f))
    assert attrs["frame"] == "LPS"


def test_slice_spacing_comes_from_positions_not_thickness_tags(tmp_path):
    f = stack(tmp_path / "s", n=4, step=3.0, SliceThickness=ds(5), SpacingBetweenSlices=ds(9))
    arr, attrs = native_read(f)
    check_world(arr, attrs["affine"], sources(f))
    assert attrs["spacing"][2] == pytest.approx(3.0, abs=1e-9)


def test_non_square_pixels_are_row_spacing_first(tmp_path):
    f = stack(tmp_path / "s", n=3, spacing=(0.5, 2.0), oblique=False)
    arr, attrs = native_read(f)
    check_world(arr, attrs["affine"], sources(f))
    assert attrs["spacing"][:2] == (0.5, 2.0)


def test_instance_number_is_not_needed_when_positions_order_the_series(tmp_path):
    f = stack(tmp_path / "s", n=4)
    victim = sorted(f.iterdir())[1]
    d = pydicom.dcmread(victim)
    del d.InstanceNumber
    d.save_as(victim)
    arr, attrs = native_read(f)
    check_world(arr, attrs["affine"], sources(f))


def test_selection_does_not_move_the_affine(tmp_path):
    """The affine describes the on-disk volume, as the NIfTI reader's does."""
    f = stack(tmp_path / "s", n=5, instances=[3, 1, 5, 2, 4])
    full = native_read(f)[1]["affine"]
    for index in [(2,), (slice(None, None, -1),), (slice(1, 3), 0)]:
        assert np.array_equal(native_read(f, index)[1]["affine"], full), index


@pytest.mark.parametrize(
    ("per_file", "match"),
    [
        (lambda k: {"SeriesInstanceUID": "1.2.3.4"} if k == 2 else {}, "SeriesInstanceUID"),
        (lambda k: {"PixelSpacing": [ds(0.9), ds(0.8)]} if k == 1 else {}, "PixelSpacing"),
        (
            lambda k: (
                {"ImageOrientationPatient": [ds(v) for v in (1, 0, 0, 0, 0, -1)]} if k == 3 else {}
            ),
            "ImageOrientationPatient",
        ),
        (lambda k: {"_pos": np.array([0.0, 0.0, 2.5 * k + (0.5 if k == 4 else 0)])}, "uniform"),
        (lambda k: {"_pos": np.array([0.0, 0.0, 0.0])}, "share a position"),
        (lambda k: {"_pos": np.array([0.3 * k, 0.0, 2.5 * k])}, "normal"),
    ],
    ids=["series_uid", "pixel_spacing", "orientation", "uneven_gap", "coincident", "sheared"],
)
def test_inconsistent_series_raise_naming_the_value(tmp_path, per_file, match):
    f = stack(tmp_path / "s", n=6, oblique=False, per_file=per_file)
    with pytest.raises(ValueError, match=match):
        native_read(f)


def test_rows_columns_differ_raises(tmp_path):
    f = stack(tmp_path / "s", n=3, oblique=False)
    write(
        f / "odd.dcm",
        np.zeros((5, 5), np.int16),
        instance=9,
        ImageOrientationPatient=[ds(v) for v in (1, 0, 0, 0, 1, 0)],
        ImagePositionPatient=[ds(-120.5), ds(33.25), ds(14.5)],
        PixelSpacing=[ds(0.9375), ds(0.8)],
    )
    with pytest.raises(ValueError, match="Rows x Columns"):
        native_read(f)


def test_partial_geometry_raises(tmp_path):
    f = stack(tmp_path / "s", n=3, oblique=False)
    write(f / "bare.dcm", np.zeros((9, 7), np.int16), instance=9)
    with pytest.raises(ValueError, match=r"ImageOrientationPatient .* differs from bare.dcm"):
        native_read(f)
    write(
        f / "bare.dcm",
        np.zeros((9, 7), np.int16),
        instance=9,
        PixelSpacing=[ds(0.9375), ds(0.8)],
        ImageOrientationPatient=[ds(v) for v in (1, 0, 0, 0, 1, 0)],
    )
    with pytest.raises(ValueError, match=r"bare.dcm: ImagePositionPatient is missing"):
        native_read(f)


def test_nibabel_cross_check(tmp_path):
    """nibabel's rotation matrix, its slice_indicator order and its first-slice origin agree."""
    pytest.importorskip("nibabel")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        from nibabel.nicom.dicomwrappers import wrapper_from_file

    f = stack(tmp_path / "s", n=6, instances=[4, 6, 1, 2, 5, 3], seed=9)
    arr, attrs = native_read(f)
    ws = sorted((wrapper_from_file(str(p)) for p in f.iterdir()), key=lambda w: w.slice_indicator)
    z = np.array([w.slice_indicator for w in ws])
    nib = ws[0].affine.copy()
    nib[:3, 2] = ws[0].rotation_matrix[:, 2] * np.diff(z).mean()
    vol = np.stack([w.get_data() for w in ws])
    # nibabel's normal is col x row, the opposite of row x col: map its slice k to N-1-k.
    flip = np.eye(4)
    flip[2, 2], flip[2, 3] = -1.0, len(ws) - 1
    nib = nib @ flip
    vol = vol[::-1]
    assert np.abs(attrs["affine"] - nib).max() <= 1e-6, f"\n{attrs['affine']}\n{nib}"
    np.testing.assert_array_equal(arr, vol)


@pytest.mark.parametrize("step", [1.0, 0.5])
def test_positions_rounded_to_three_decimals_are_still_a_uniform_stack(tmp_path, step):
    # Scanners write ImagePositionPatient as short decimals; on an oblique stack the rounding
    # alone exceeds a tolerance relative to a 1 mm gap, and the series raised "gantry tilt".
    rot = rotation(0)
    normal = np.cross(rot[0], rot[1])
    origin = np.array([-120.5, 33.25, 7.0])
    f = stack(
        tmp_path / "s",
        n=40,
        step=step,
        per_file=lambda k: {"_pos": np.round(origin + step * k * normal, 3)},
    )
    arr, meta = native_read(f)
    assert arr.shape[-1] == 40 or arr.shape[0] == 40
    assert meta["spacing"][2] == pytest.approx(step, abs=1e-3)


def test_an_unreadable_slice_raises_instead_of_shortening_the_series(tmp_path):
    f = stack(tmp_path / "s", n=6)
    victim = sorted(f.iterdir())[0]
    victim.chmod(0)
    try:
        if os.access(victim, os.R_OK):
            pytest.skip("running as a user that ignores file modes")
        with pytest.raises(ValueError, match=victim.name):
            native_read(f)
    finally:
        victim.chmod(0o644)


def test_a_non_dicom_file_in_the_folder_is_still_skipped(tmp_path):
    f = stack(tmp_path / "s", n=4)
    (f / "notes.txt").write_text("not dicom")
    (f / "long.bin").write_bytes(bytes(4096))
    assert 4 in native_read(f)[0].shape
