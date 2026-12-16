"""Gap 5: user block, SWMR and libver, written here and read by h5py (and the reverse)."""

import subprocess
import sys

import h5py
import numpy as np
import pytest
from spectramr_io import _native

native = pytest.importorskip("spectramr_io", reason="build it first")


@pytest.mark.parametrize("size", [512, 1024, 4096])
def test_user_block_written_here_is_read_by_h5py(tmp_path, size):
    a = np.arange(10, dtype="<i4")
    native.write_h5(tmp_path / "u.h5", {"a": a}, userblock_size=size, attrs={"k": 1})
    with h5py.File(tmp_path / "u.h5") as f:
        assert f.userblock_size == size and (f["a"][()] == a).all() and f.attrs["k"] == 1
    assert open(tmp_path / "u.h5", "rb").read(size) == bytes(size)


def test_user_block_written_by_h5py_reads_here(tmp_path):
    with h5py.File(tmp_path / "h.h5", "w", userblock_size=1024) as f:
        f["a"] = np.arange(6, dtype="<f4")
    data, _ = native.read_hdf5(str(tmp_path / "h.h5"), "a")
    assert data.tolist() == list(range(6))


@pytest.mark.parametrize("libver", [("earliest", "v108"), ("v108", "v108"), "latest", "v110"])
def test_libver_files_read_by_h5py_and_the_reverse(tmp_path, libver):
    native.write_h5(tmp_path / "l.h5", {"a": np.arange(4.0)}, libver=libver)
    with h5py.File(tmp_path / "l.h5") as f:
        assert f["a"][()].tolist() == [0, 1, 2, 3]
    with h5py.File(tmp_path / "o.h5", "w", libver=libver) as f:
        f["a"] = np.arange(4.0)
    assert native.read_hdf5(str(tmp_path / "o.h5"), "a")[0].tolist() == [0, 1, 2, 3]


def test_unknown_or_inconsistent_options_raise(tmp_path):
    p = tmp_path / "x.h5"
    for kw in ({"libver": "v999"}, {"libver": "v112"}, {"libver": ("v110", "v200")}, {"libver": ("v110", "v108")}, {"userblock_size": 100},
               {"userblock_size": 1000}, {"swmr": True}, {"libver": "earliest", "swmr": True}):
        with pytest.raises(ValueError):
            native.write_h5(p, {"a": np.zeros(1)}, **kw)


def test_swmr_file_is_read_by_a_forked_h5py_swmr_reader(tmp_path):
    p = tmp_path / "s.h5"
    native.write_h5(p, {"a": np.arange(5, dtype="<i2")}, libver="latest", swmr=True)
    code = ("import h5py,sys;f=h5py.File(sys.argv[1],'r',libver='latest',swmr=True);"
            "print(f['a'][()].tolist())")
    out = subprocess.run([sys.executable, "-c", code, str(p)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[0, 1, 2, 3, 4]"
    assert native.read_hdf5(str(p), "a")[0].tolist() == [0, 1, 2, 3, 4]
