"""Gap 2: variable-length arrays and fixed-length strings, both ways against h5py."""

import h5py
import numpy as np
import pytest
from _gap_helpers import same
from spectramr_io import _native

native = pytest.importorskip("spectramr_io", reason="build it first")


def test_vlen_float_dataset_round_trips(tmp_path):
    v = np.empty(4, object)
    for i in range(4):
        v[i] = np.arange(i + 1, dtype="<f4")
    native.write_h5(tmp_path / "v.h5", {"v": v.astype(h5py.vlen_dtype(np.dtype("<f4")))})
    with h5py.File(tmp_path / "v.h5") as f:
        assert h5py.check_vlen_dtype(f["v"].dtype) == np.dtype("<f4")
        same(f["v"][()], v)
    spec, shape, vals = _native.hdf5_vlen(str(tmp_path / "v.h5"), "v")
    assert shape == (4,)
    assert [np.frombuffer(b, "<f4").tolist() for b in vals] == [x.tolist() for x in v]


def test_fixed_length_strings_are_written_fixed(tmp_path):
    s = np.array([b"ab", b"cde", b""], "S4")
    native.write_h5(tmp_path / "s.h5", {"s": s})
    with h5py.File(tmp_path / "s.h5") as f:
        assert f["s"].dtype == np.dtype("S4")
        same(f["s"][()], s)
    with h5py.File(tmp_path / "h.h5", "w") as f:
        f["s"] = s
    same(_native.hdf5_string(str(tmp_path / "h.h5"), "s"), s)


def test_ismrmrd_header_is_a_vlen_string_dataset(tmp_path):
    xml = b"<ismrmrdHeader><a>1</a></ismrmrdHeader>"
    native.write_h5(tmp_path / "x.h5", {}, strings={"dataset/xml": xml})
    with h5py.File(tmp_path / "x.h5") as f:
        assert f["dataset/xml"][()] == xml and h5py.check_string_dtype(f["dataset/xml"].dtype)


def test_planted_wrong_string_fails_the_comparison(tmp_path):
    s = np.array([b"ab"], "S4")
    native.write_h5(tmp_path / "s.h5", {"s": s})
    with h5py.File(tmp_path / "s.h5") as f:
        with pytest.raises(AssertionError):
            same(f["s"][()], np.array([b"ac"], "S4"))
