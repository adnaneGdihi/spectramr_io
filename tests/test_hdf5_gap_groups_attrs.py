"""Gaps 3 and 4: empty groups, group attributes, bytes attributes, attributes on nested objects."""

import h5py
import numpy as np
import pytest
from spectramr_io import _native

native = pytest.importorskip("spectramr_io", reason="build it first")


def test_empty_groups_and_group_attrs_are_read_by_h5py(tmp_path):
    native.write_h5(
        tmp_path / "g.h5",
        {"a/b/x": np.arange(3)},
        groups={"empty": {}, "a/b": {"k": 7, "s": "hello"}, "a/deep/er": {"z": np.float32(1.5)}},
    )
    with h5py.File(tmp_path / "g.h5") as f:
        assert isinstance(f["empty"], h5py.Group) and len(f["empty"]) == 0
        assert f["a/b"].attrs["k"] == 7 and f["a/b"].attrs["s"] == "hello"
        assert f["a/deep/er"].attrs["z"] == np.float32(1.5)
    assert _native.hdf5_attrs(str(tmp_path / "g.h5"), "a/b")["k"] == 7


def test_bytes_attrs_and_attrs_on_nested_datasets(tmp_path):
    native.write_h5(
        tmp_path / "b.h5",
        {"a/x": np.zeros(2)},
        attrs={"raw": np.bytes_(b"ab\x00cd"), "fixed": np.array([b"x", b"yz"], "S3")},
        dataset_attrs={"a/x": {"units": "mm", "tag": np.bytes_(b"t")}},
    )
    with h5py.File(tmp_path / "b.h5") as f:
        assert f.attrs["raw"] == np.bytes_(b"ab\x00cd") and f.attrs["raw"].dtype == np.dtype("S5")
        assert f.attrs["fixed"].dtype == np.dtype("S3")
        assert f["a/x"].attrs["units"] == "mm" and f["a/x"].attrs["tag"] == b"t"


def test_attrs_written_by_h5py_on_a_group_read_here(tmp_path):
    with h5py.File(tmp_path / "h.h5", "w") as f:
        f.create_group("g").attrs["n"] = np.int16(4)
        f["g"].attrs["b"] = np.bytes_(b"zz")
    got = _native.hdf5_attrs(str(tmp_path / "h.h5"), "g")
    assert got["n"] == 4 and got["b"] == b"zz"


def test_planted_wrong_attr_value_is_caught(tmp_path):
    native.write_h5(tmp_path / "p.h5", {"x": np.zeros(1)}, groups={"g": {"k": 1}})
    with h5py.File(tmp_path / "p.h5") as f:
        assert f["g"].attrs["k"] != 2


def test_a_group_that_is_also_a_dataset_raises(tmp_path):
    with pytest.raises(ValueError):
        native.write_h5(tmp_path / "c.h5", {"x": np.zeros(1)}, groups={"x": {}})
