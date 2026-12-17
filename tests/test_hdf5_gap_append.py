"""Gap 7: ``append_h5`` strings and dataset attributes; ``rewrite_h5`` deletes nested paths and
leaves a sibling that shares a prefix alone."""

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first")


def _seed(p):
    native.write_h5(p, {"a/x": np.arange(3), "a/xy": np.arange(4), "b": np.zeros(2)},
                    groups={"a": {"k": 1}})


def test_append_strings_and_dataset_attrs(tmp_path):
    p = tmp_path / "a.h5"
    _seed(p)
    native.append_h5(p, {"c": np.ones(2)}, strings={"s": b"hi"},
                     dataset_attrs={"a/x": {"u": "mm"}, "a": {"k": 2}}, attrs={"root": 1})
    with h5py.File(p) as f:
        assert f["s"][()] == b"hi" and f["a/x"].attrs["u"] == "mm"
        assert f["a"].attrs["k"] == 2 and f.attrs["root"] == 1
        assert f["a/xy"][()].tolist() == [0, 1, 2, 3] and f["c"][()].tolist() == [1, 1]


def test_append_to_an_existing_dataset_name_raises(tmp_path):
    p = tmp_path / "a.h5"
    _seed(p)
    with pytest.raises(ValueError):
        native.append_h5(p, {"b": np.ones(1)})


def test_drop_a_nested_path_keeps_its_prefix_sibling(tmp_path):
    p = tmp_path / "a.h5"
    _seed(p)
    native.rewrite_h5(p, tmp_path / "o.h5", drop=["a/x"])
    with h5py.File(tmp_path / "o.h5") as f:
        assert "a/x" not in f and "a/xy" in f and "b" in f and f["a"].attrs["k"] == 1


def test_drop_a_group_removes_everything_below(tmp_path):
    p = tmp_path / "a.h5"
    _seed(p)
    native.rewrite_h5(p, tmp_path / "o.h5", drop=["a"])
    with h5py.File(tmp_path / "o.h5") as f:
        assert list(f) == ["b"]


def test_drop_of_a_missing_path_raises(tmp_path):
    p = tmp_path / "a.h5"
    _seed(p)
    with pytest.raises(KeyError):
        native.rewrite_h5(p, tmp_path / "o.h5", drop=["a/nope"])


def _dense(p):
    with h5py.File(p, "w", libver="latest") as f:
        g = f.create_group("g")
        for i in range(20):
            g[f"d{i:02d}"] = np.full(2, i, "<i4")


def test_a_group_with_dense_link_storage_is_copied_and_appended_to(tmp_path):
    # A libver='latest' group past 8 links keeps its links in a fractal heap; release handled it.
    p = tmp_path / "dense.h5"
    _dense(p)
    native.rewrite_h5(p, tmp_path / "o.h5", attrs={"k": 1})
    native.append_h5(tmp_path / "o.h5", {"extra": np.zeros(1)})
    with h5py.File(tmp_path / "o.h5") as f:
        assert sorted(f["g"]) == [f"d{i:02d}" for i in range(20)] and "extra" in f
        assert all((f[f"g/d{i:02d}"][()] == i).all() for i in range(20))


def test_a_dense_group_with_a_soft_link_still_raises_on_copy(tmp_path):
    p = tmp_path / "dense.h5"
    _dense(p)
    with h5py.File(p, "a") as f:
        f["g/soft"] = h5py.SoftLink("/g/d00")
    with pytest.raises(NotImplementedError, match="soft link"):
        native.rewrite_h5(p, tmp_path / "o.h5")
