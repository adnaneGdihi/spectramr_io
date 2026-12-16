"""Gap 8: ``maxshape`` and scalar datasets, written here and read by h5py, and extensible-array
indexes (one unlimited axis) read here."""

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first")


def test_maxshape_written_here_is_resizable_in_h5py(tmp_path):
    a = np.arange(12, dtype="<f4").reshape(3, 4)
    native.write_h5(tmp_path / "r.h5", {"a": a}, maxshape={"a": (None, 4)}, chunks={"a": (1, 4)})
    with h5py.File(tmp_path / "r.h5", "r+") as f:
        d = f["a"]
        assert d.maxshape == (None, 4) and d.chunks == (1, 4)
        d.resize(5, axis=0)
        d[3:] = 9
    with h5py.File(tmp_path / "r.h5") as f:
        assert f["a"][:3].tolist() == a.tolist() and (f["a"][3:] == 9).all()


def test_empty_resizable_dataset_and_scalar_data(tmp_path):
    native.write_h5(tmp_path / "e.h5", {"e": np.zeros((0, 3), "<f8"), "s": np.asarray(2.5)},
                    maxshape={"e": (None, 3)})
    with h5py.File(tmp_path / "e.h5") as f:
        assert f["e"].shape == (0, 3) and f["e"].maxshape == (None, 3)
        assert f["s"].shape == () and f["s"][()] == 2.5


@pytest.mark.parametrize("rows", [1, 33, 500])
def test_extensible_array_dataset_read_matches_h5py(tmp_path, rows):
    p = tmp_path / "ea.h5"
    a = np.random.default_rng(rows).standard_normal((rows, 4)).astype("<f4")
    with h5py.File(p, "w", libver="latest") as f:
        f.create_dataset("x", data=a, chunks=(1, 4), maxshape=(None, 4), compression="gzip")
    assert native.read_hdf5(str(p), "x")[0].tobytes() == a.tobytes()


def test_maxshape_below_shape_raises(tmp_path):
    with pytest.raises(ValueError, match="maxshape"):
        native.write_h5(tmp_path / "x.h5", {"a": np.zeros((3, 4))}, maxshape={"a": (2, 4)})
