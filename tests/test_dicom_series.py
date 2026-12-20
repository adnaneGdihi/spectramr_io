"""Rust DICOM reader vs the facade: series ordering, selectors and geometry."""

import numpy as np
import pytest
from _dicom_oracle import check, native_read, pydicom
from spectramr_io.testing.dicom import ds, rotation, write, write_series

SERIES_INDEXES = [
    (),
    (3,),
    (np.int64(-1),),
    (slice(2, 6),),
    (slice(None, None, -1),),
    (slice(1, None, 2), slice(None, None, -1), 5),
    (-2, slice(3, 9), slice(None, None, -3)),
    (slice(None), slice(None, None, -1)),
]


@pytest.mark.parametrize("index", SERIES_INDEXES, ids=str)
def test_ct_like_int16_series_with_rescale(tmp_path, index):
    folder = write_series(tmp_path / "ct", RescaleSlope=ds(0.5), RescaleIntercept=ds(-1024))
    arr, attrs = check(folder, index)
    assert arr.dtype == np.float64 and attrs["scaling_applied"]


@pytest.mark.parametrize("index", SERIES_INDEXES[:4], ids=str)
def test_mr_uint16_oblique_series(tmp_path, index):
    folder = write_series(
        tmp_path / "mr", dtype=np.uint16, seed=3, oblique=True, SliceThickness=ds(3)
    )
    arr, attrs = check(folder, index)
    assert arr.dtype == np.uint16 and attrs["affine"] is not None
    assert not np.allclose(attrs["affine"][:3, :3], np.diag(np.diag(attrs["affine"][:3, :3])))


def test_series_order_does_not_follow_file_names(tmp_path):
    folder = write_series(tmp_path / "s", n=5)
    arr, _ = check(folder)
    files = sorted(folder.iterdir(), key=lambda f: int(pydicom.dcmread(f).InstanceNumber))
    np.testing.assert_array_equal(arr, np.stack([pydicom.dcmread(f).pixel_array for f in files]))


def test_single_file_geometry_from_slice_thickness(tmp_path):
    rot = rotation(7)
    geo = {
        "ImageOrientationPatient": [ds(v) for v in (*rot[0], *rot[1])],
        "ImagePositionPatient": [ds(1.5), ds(-2), ds(3)],
        "PixelSpacing": [ds(0.5), ds(0.75)],
    }
    px = np.ones((4, 4), np.uint16)
    _, attrs = check(write(tmp_path / "a.dcm", px, SliceThickness=ds(2.2), **geo))
    assert attrs["spacing"] == (0.5, 0.75, 2.2)
    _, attrs = check(write(tmp_path / "b.dcm", px, **geo))
    assert attrs["affine"] is None and attrs["spacing"] == (0.5, 0.75, None)
    _, attrs = check(write(tmp_path / "c.dcm", px))
    assert attrs["affine"] is None and attrs["spacing"] is None


def test_series_spacing_from_positions_beats_slice_thickness(tmp_path):
    folder = write_series(tmp_path / "s", oblique=True, seed=11, SliceThickness=ds(9))
    _, attrs = check(folder)
    assert attrs["spacing"][2] != 9.0


def test_series_read_in_forked_child_after_parent_used_threads(tmp_path):
    """A forked DataLoader worker must not deadlock on a thread pool inherited from the parent."""
    import os
    import signal

    folder = write_series(tmp_path / "s", n=6)
    native_read(folder)  # the parent has run the multi-threaded path before forking
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)
        try:
            ok = native_read(folder)[0].shape[0] == 6
        finally:
            os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status {status}"
