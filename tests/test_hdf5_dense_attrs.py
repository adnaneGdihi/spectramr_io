"""Attributes past HDF5's limit of 8 in the object header, against h5py: in a header, in its continuation, in a heap."""

from pathlib import Path

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: maturin develop")
from spectramr_io.write import append_h5, rewrite_h5

VALUES = [1.5, "text", "é", "", np.arange(3, dtype="<i2"), ["a", "", "bcd"], np.bytes_(b"zz"), 7]
GOLDEN = Path(__file__).parent / "goldens" / "hdf5_two_infos_golden.npz"
OBJECTS = ["/", "g", "a/g", "g/x"]


def values(prefix, n):
    return {f"{prefix}{i}": VALUES[i % len(VALUES)] for i in range(n)}


def by_native(path, n, **options):
    own = values("a", n)
    native.write_h5(path, {"g/x": np.zeros((2, 2), "f4")}, attrs=own, dataset_attrs={"g/x": own},
                    groups={"g": own, "a/g": own}, **options)  # fmt: skip


def by_h5py(path, n, track=False):
    with h5py.File(path, "w", track_order=track) as f:
        f.create_group("g", track_order=track)
        f.create_group("a/g", track_order=track)
        f["g"].create_dataset("x", data=np.zeros((2, 2), "f4"), track_order=track)
        extend(f, "a", n)


def extend(f, prefix, n):
    for name in OBJECTS:
        for k, v in values(prefix, n).items():
            f[name].attrs[k] = v


def assert_all_read(path, count, objects=OBJECTS):
    with h5py.File(path) as f:
        for name in objects:
            want, got = dict(f[name].attrs), native.hdf5_attrs(str(path), name)
            assert len(want) == count and set(got) == set(want), name
            for k, v in want.items():
                assert np.array_equal(got[k], v), (name, k)
                if not isinstance(v, np.ndarray) or v.dtype.kind != "O":
                    assert np.asarray(got[k]).dtype == np.asarray(v).dtype, (name, k)


def info_messages(path, name):
    """The attribute info messages in the header that ``write_h5`` wrote for ``name``."""
    with h5py.File(path) as f:
        at = h5py.h5o.get_info(f[name].id).addr
    data, found = path.read_bytes(), 0
    size, at = int.from_bytes(data[at + 6 : at + 10], "little"), at + 10
    end = at + size
    while at < end:
        found += data[at] == 0x15
        at += 4 + int.from_bytes(data[at + 1 : at + 3], "little")
    return found


@pytest.mark.parametrize("options", [{}, {"libver": "latest"}, {"userblock_size": 512}])
@pytest.mark.parametrize(("n", "more"), [(1, 2), (4, 5), (7, 1), (7, 2), (8, 1), (8, 20), (12, 3)])
def test_a_file_of_ours_that_h5py_extends(tmp_path, n, more, options):
    p = tmp_path / "f.h5"
    by_native(p, n, **options)
    assert_all_read(p, n)
    with h5py.File(p, "r+") as f:
        extend(f, "b", more)
    assert_all_read(p, n + more)


@pytest.mark.parametrize(("which", "count"), [("compact", 7), ("dense", 14)])
def test_groups_with_two_info_messages_are_read(tmp_path, which, count):
    """As spectramr_io up to 0.1.3 wrote them; libhdf5 keeps the first message up to date."""
    p, q = tmp_path / "f.h5", tmp_path / "q.h5"
    p.write_bytes(np.load(GOLDEN)[which].tobytes())
    assert_all_read(p, count, ["g", "a/g"])
    rewrite_h5(p, q)
    assert_all_read(q, count, ["g", "a/g"])


def test_an_object_has_one_attribute_info_message(tmp_path):
    by_native(tmp_path / "f.h5", 3)
    assert [info_messages(tmp_path / "f.h5", name) for name in OBJECTS] == [1, 1, 1, 1]


@pytest.mark.parametrize("track", [False, True])
@pytest.mark.parametrize("n", [3, 8, 9, 24, 300])
def test_a_file_of_h5py(tmp_path, n, track):
    p = tmp_path / "f.h5"
    by_h5py(p, n, track)
    assert_all_read(p, n)
    with h5py.File(p, "r+") as f:
        extend(f, "b", 3)
        for name in OBJECTS:
            del f[name].attrs["a0"]
    assert_all_read(p, n + 2)


def test_an_attribute_larger_than_a_header_message(tmp_path):
    p = tmp_path / "f.h5"
    by_native(p, 2)
    big = np.arange(20_000, dtype="<f8")
    with h5py.File(p, "r+", libver="latest") as f:
        for name in OBJECTS:
            f[name].attrs["big"] = big
    assert_all_read(p, 3)


@pytest.mark.parametrize("make", [by_native, by_h5py])
def test_a_copy_and_an_append_keep_them(tmp_path, make):
    p, q = tmp_path / "f.h5", tmp_path / "q.h5"
    make(p, 7)
    with h5py.File(p, "r+") as f:
        extend(f, "b", 9)
    rewrite_h5(p, q)
    assert_all_read(q, 16)
    append_h5(p, {"z": np.zeros(2)})
    assert_all_read(p, 16)
