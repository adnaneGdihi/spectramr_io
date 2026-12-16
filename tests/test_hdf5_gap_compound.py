"""Gap 1: compound dtypes. h5py reads what ``write_h5`` writes (ISMRMRD acquisition records with
vlen members, MATLAB ``{real, imag}`` complex) and the native reader reads what h5py writes."""

import h5py
import numpy as np
import pytest
from _gap_helpers import COMPLEX_RI, ISMRMRD, acquisitions, records, same
from spectramr_io import _native

native = pytest.importorskip("spectramr_io", reason="build it first")


def test_ismrmrd_records_written_here_read_back_by_h5py(tmp_path):
    a = acquisitions(5)
    native.write_h5(tmp_path / "a.h5", {"dataset/data": a})
    with h5py.File(tmp_path / "a.h5") as f:
        d = f["dataset/data"]
        assert d.shape == (5,) and d.dtype.names == ISMRMRD.names
        assert d.dtype["head"] == ISMRMRD["head"] and h5py.check_vlen_dtype(d.dtype["traj"])
        same(d[()], a.astype(d.dtype))


def test_ismrmrd_records_written_by_h5py_read_back_here(tmp_path):
    a = acquisitions(3)
    with h5py.File(tmp_path / "o.h5", "w") as f:
        f.create_dataset("data", data=a)
    info = _native.hdf5_info(str(tmp_path / "o.h5"), "data")
    assert info["shape"] == (3,) and info["dtype"]["names"] == ["head", "traj", "data"]


@pytest.mark.parametrize("names", [("real", "imag"), ("re", "im")])
def test_matlab_complex_pairs_round_trip_both_ways(tmp_path, names):
    dt = np.dtype([(names[0], "<f8"), (names[1], "<f8")])
    a = np.zeros((4, 3), dt)
    a[names[0]] = np.arange(12).reshape(4, 3)
    a[names[1]] = -np.arange(12).reshape(4, 3)
    native.write_h5(tmp_path / "m.h5", {"x": a})
    with h5py.File(tmp_path / "m.h5") as f:
        same(f["x"][()], a)
    with h5py.File(tmp_path / "h.h5", "w") as f:
        f["x"] = a
    same(records(tmp_path / "h.h5", "x"), a)


def test_planted_wrong_dtype_fails_the_comparison(tmp_path):
    a = np.zeros(2, COMPLEX_RI)
    native.write_h5(tmp_path / "p.h5", {"x": a})
    with h5py.File(tmp_path / "p.h5") as f:
        with pytest.raises(AssertionError):
            same(f["x"][()], a.astype([("real", "<f8"), ("imag", "<f4")]))


def test_a_vlen_member_with_the_wrong_item_type_raises(tmp_path):
    bad = np.zeros(1, ISMRMRD)
    bad["traj"][0] = np.arange(3, dtype="<f8")
    with pytest.raises(ValueError, match="float64"):
        native.write_h5(tmp_path / "b.h5", {"x": bad})
