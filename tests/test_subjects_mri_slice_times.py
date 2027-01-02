"""Slice times from a BIDS sidecar and a NIfTI header, and when two images lie on one grid."""

from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import pytest

sio = pytest.importorskip("spectramr_io")
pytest.importorskip("torch")
from _volume_samples import stage, subject
from spectramr_io.subjects.mri import slice_times as st
from spectramr_io.subjects.mri.reference_grid import grid_step, same_grid


@pytest.fixture
def run(tmp_path):
    """Write the sidecar of a run; the path of its image."""
    st.read_slice_times.cache_clear()

    def write(**said):
        (tmp_path / "a_bold.json").write_text(json.dumps(said))
        return str(tmp_path / "a_bold.nii.gz")

    return write


def test_the_sidecar_gives_times_axis_and_repetition(run):
    got = st.read_slice_times(run(SliceTiming=[0, 1, 0.5], RepetitionTime=2), "sidecar", None)
    assert (got.seconds, got.axis, got.tr_s) == ((0.0, 1.0, 0.5), 2, 2.0)
    assert got.middle_s == 0.5
    st.read_slice_times.cache_clear()
    path = run(SliceTiming=[0, 1, 0.5], SliceEncodingDirection="j-")
    assert st.read_slice_times(path, "sidecar", 1).seconds == (0.5, 1.0, 0.0)
    with pytest.raises(ValueError, match="contradicts"):
        st.read_slice_times(path, "sidecar", 2)


@pytest.mark.parametrize(
    ("said", "match"),
    [
        ({}, "no SliceTiming"),
        ({"SliceTiming": [0], "SliceEncodingDirection": "x"}, "Direction 'x'"),
        ({"SliceTiming": [0, -1]}, "not seconds >= 0"),
    ],
)
def test_a_sidecar_without_usable_times_is_refused(run, said, match):
    with pytest.raises(ValueError, match=match):
        st.read_slice_times(run(**said), "sidecar", None)


def test_a_missing_file_and_an_unknown_source_are_named(tmp_path):
    st.read_slice_times.cache_clear()
    with pytest.raises(FileNotFoundError, match=r"b\.json"):
        st.read_slice_times(str(tmp_path / "b.nii"), "sidecar", None)
    with pytest.raises(FileNotFoundError, match=r"b\.nii"):
        st.read_slice_times(str(tmp_path / "b.nii"), "header", None)
    with pytest.raises(ValueError, match="'sidecar', 'header'"):
        st.read_slice_times(str(tmp_path / "b.nii"), "dicom", None)


def test_the_header_gives_the_times_of_its_slice_code(tmp_path):
    path = tmp_path / "c.nii"
    image = nib.Nifti1Image(np.zeros((4, 4, 3, 2), np.float32), np.diag([2.0, 2, 2, 1]))
    image.to_filename(path)
    st.read_slice_times.cache_clear()
    with pytest.raises(ValueError, match=r"c\.nii"):
        st.read_slice_times(str(path), "header", None)
    image.header.set_dim_info(slice=2)
    image.header.set_xyzt_units("mm", "sec")
    image.header["slice_code"], image.header["slice_duration"] = 2, 0.5  # descending
    image.to_filename(path)
    got = st.read_slice_times(str(path), "header", None)
    np.testing.assert_allclose(got.seconds, [1.0, 0.5, 0.0])
    assert got.axis == 2


def test_the_stage_reads_the_sidecar_beside_the_image_of_the_sample(run):
    want = stage("SliceTimingCorrection")
    name = "SliceTimingCorrection"
    given = subject(name)
    given["source_path"] = run(SliceTiming=list(want.times), RepetitionTime=2)
    got = stage(name, times="sidecar", slice_axis=None, tr_s=None)(given)
    assert sio.Compose([want])(subject(name))["input"].data.equal(got["input"].data)


def test_two_images_lie_on_one_grid_within_a_part_of_a_voxel():
    at, size = np.diag([2.0, 2, 2, 1]), (8, 9, 10)
    near, far = at.copy(), at.copy()
    near[0, 3], far[0, 3] = 0.05, 1.0
    assert same_grid(size, at, near) and not same_grid(size, at, far)
    far[0, 3] = 4.0
    assert grid_step("a", "b", {"a": (size, at), "b": (size, near)}) == "keep"
    assert grid_step("a", "b", {"a": (size, at), "b": (size, far)}) == "resample"
    far[0, 3] = 500.0
    with pytest.raises(ValueError, match="'b' covers 0% of 'a'.*register_to_reference"):
        grid_step("a", "b", {"a": (size, at), "b": (size, far)})
    with pytest.raises(ValueError, match="'b' has no position in space"):
        grid_step("a", "b", {"a": (size, at), "b": ((4, 4, 4), np.eye(4))})
