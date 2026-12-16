"""The native HDF5 reader on a file whose writer still has it open, as h5py's ``swmr=True`` reader
sees it (gan_mri's ``h5_handle_cache`` relies on this). A writer process holds the file in SWMR
mode (``libver='latest'``, superblock v3), resizes and flushes a chunked dataset, and the reader
reads the rows flushed so far; h5py's own SWMR reader is the oracle. Standalone: run with
``pytest --noconftest``.

Covered: (1) opening and reading a live file; (2) after the writer appends or overwrites, the
handle cached by the previous read is not served stale, and a row past the flushed extent raises;
(3) a file rewritten in place or replaced by a new inode is reopened. No live-specific code is
needed: every read stats the path, and a changed size, mtime or inode reopens the file. A dataset
with one unlimited axis (extensible-array index) reads like any other, checksums verified.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
native = pytest.importorskip("spectramr_io._native", reason="build it first: maturin develop")

ROW = (4, 8)
WRITER = r"""
import sys, h5py, numpy as np
path, libver, maxshape = sys.argv[1], tuple(sys.argv[2].split(",")), eval(sys.argv[3])
f = h5py.File(path, "w", libver=libver if len(libver) > 1 else libver[0])
f.create_dataset("fixed", data=np.arange(12, dtype=np.int16).reshape(3, 4))
d = f.create_dataset("kspace", shape=(0, 4, 8), maxshape=maxshape, chunks=(1, 4, 8),
                     dtype=np.float32)
f.swmr_mode = True
f.flush()
print("ready", flush=True)
for line in sys.stdin:
    op, *arg = line.split()
    if op == "append":
        n, k = d.shape[0], int(arg[0])
        d.resize(n + k, axis=0)
        d[n:] = np.arange(n, n + k, dtype=np.float32)[:, None, None] + np.zeros((4, 8), np.float32)
        d.flush()
    elif op == "scale":
        d[:] = d[:] * np.float32(arg[0])
        d.flush()
    elif op == "close":
        f.close()
        print("closed", flush=True)
        break
    print("flushed", d.shape[0], flush=True)
"""


class Writer:
    """A writer process holding ``path`` open in SWMR mode; each call returns once it flushed."""

    def __init__(self, path, libver="latest", maxshape="(None, None, 8)"):
        self.p = subprocess.Popen(
            [sys.executable, "-c", WRITER, str(path), libver, maxshape],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        assert self.p.stdout.readline().startswith("ready")

    def send(self, cmd):
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()
        return self.p.stdout.readline().split()

    def append(self, k):
        return int(self.send(f"append {k}")[1])

    def close(self):
        if self.p.poll() is None:
            assert self.send("close") == ["closed"]
        self.p.wait(timeout=30)


# Two unlimited axes index chunks with a v2 B-tree, a bounded maxshape with a fixed array; both
# stay resizable under SWMR, as does one unlimited axis (an extensible array).
LAYOUTS = {
    "btree2_latest": ("latest", "(None, None, 8)"),
    "btree2_v110": ("v110,latest", "(None, None, 8)"),
    "fixed_array": ("latest", "(64, 4, 8)"),
}


@pytest.fixture(params=LAYOUTS.values(), ids=LAYOUTS.keys())
def writer(request, tmp_path):
    native.hdf5_close_all()
    w = Writer(tmp_path / "live.h5", *request.param)
    w.path = str(tmp_path / "live.h5")
    yield w
    w.close()
    native.hdf5_close_all()


def oracle(path, sel=slice(None)):
    with h5py.File(path, "r", libver="latest", swmr=True) as f:
        return f["kspace"][sel]


def rows(n0, n1):
    return np.arange(n0, n1, dtype=np.float32)[:, None, None] + np.zeros(ROW, np.float32)


def test_live_file_opens_and_reads_flushed_rows(writer):
    with open(writer.path, "rb") as f:
        head = f.read(12)
    assert head[8] == 3 and head[11] & 0x04  # superblock v3, SWMR-write flag set by the live writer
    assert native.read_hdf5(writer.path, "kspace")[0].shape == (0, *ROW)
    fixed, _ = native.read_hdf5(writer.path, "fixed")
    np.testing.assert_array_equal(fixed, np.arange(12, dtype=np.int16).reshape(3, 4))
    n = writer.append(5)
    data, _ = native.read_hdf5(writer.path, "kspace")
    np.testing.assert_array_equal(data, rows(0, n))
    np.testing.assert_array_equal(data, oracle(writer.path))
    part, _ = native.read_hdf5(writer.path, "kspace", selector=(slice(1, 3),))
    np.testing.assert_array_equal(part, rows(1, 3))


def test_cached_handle_sees_appended_rows(writer):
    writer.append(3)
    first, _ = native.read_hdf5(writer.path, "kspace")
    assert first.shape[0] == 3 and native.hdf5_open_files() >= 1
    for total in (5, 9, 30):
        n = writer.append(total - native.read_hdf5(writer.path, "kspace")[0].shape[0])
        data, _ = native.read_hdf5(writer.path, "kspace")
        np.testing.assert_array_equal(data, rows(0, n))
        np.testing.assert_array_equal(data, oracle(writer.path))
        assert native.hdf5_open_files() == 1  # the handle of the older version was closed
        row, _ = native.read_hdf5(writer.path, "kspace", selector=n - 1)
        np.testing.assert_array_equal(row, rows(n - 1, n)[0])


def test_cached_handle_sees_rows_overwritten_in_place(writer):
    writer.append(4)
    before, _ = native.read_hdf5(writer.path, "kspace")
    writer.send("scale 2")
    after, _ = native.read_hdf5(writer.path, "kspace")
    np.testing.assert_array_equal(after, before * 2)
    np.testing.assert_array_equal(after, oracle(writer.path))


def test_row_past_flushed_extent_raises_and_slices_clip(writer):
    n = writer.append(2)
    native.read_hdf5(writer.path, "kspace")
    with pytest.raises((IndexError, ValueError)):
        native.read_hdf5(writer.path, "kspace", selector=n)
    # A slice past the extent clips to the flushed rows, as numpy and h5py's SWMR reader do.
    clipped, _ = native.read_hdf5(writer.path, "kspace", selector=(slice(0, n + 4),))
    np.testing.assert_array_equal(clipped, oracle(writer.path, slice(0, n + 4)))
    assert clipped.shape[0] == n


def test_closed_writer_file_reads_complete(writer):
    n = writer.append(7)
    native.read_hdf5(writer.path, "kspace")
    writer.close()
    data, _ = native.read_hdf5(writer.path, "kspace")
    np.testing.assert_array_equal(data, rows(0, n))


def test_one_unlimited_axis_reads_and_is_not_stale(tmp_path):
    path = tmp_path / "ea.h5"
    w = Writer(path, "latest", "(None, 4, 8)")
    try:
        n = w.append(3)
        data, _ = native.read_hdf5(str(path), "kspace")
        np.testing.assert_array_equal(data, rows(0, n))
        n = w.append(40)
        data, _ = native.read_hdf5(str(path), "kspace")
        np.testing.assert_array_equal(data, rows(0, n))
    finally:
        w.close()
        native.hdf5_close_all()


def write_plain(path, value, n):
    with h5py.File(path, "w") as f:
        f["kspace"] = np.full((n, *ROW), value, np.float32)


@pytest.mark.parametrize("how", ["in_place", "replace"])
def test_rewritten_file_is_reopened(tmp_path, how):
    native.hdf5_close_all()
    path = tmp_path / "r.h5"
    write_plain(path, 1.0, 3)
    np.testing.assert_array_equal(native.read_hdf5(str(path), "kspace")[0], np.ones((3, *ROW)))
    ino = os.stat(path).st_ino
    if how == "in_place":
        write_plain(path, 2.0, 5)
    else:
        write_plain(tmp_path / "r.tmp", 2.0, 5)
        os.replace(tmp_path / "r.tmp", path)
        assert os.stat(path).st_ino != ino
    data, _ = native.read_hdf5(str(path), "kspace")
    np.testing.assert_array_equal(data, np.full((5, *ROW), 2.0, np.float32))
    native.hdf5_close_all()


def test_live_writer_then_rewrite_reopens(writer, tmp_path):
    writer.append(4)
    native.read_hdf5(writer.path, "kspace")
    writer.close()
    write_plain(tmp_path / "n.tmp", 7.0, 2)
    os.replace(tmp_path / "n.tmp", writer.path)
    data, _ = native.read_hdf5(writer.path, "kspace")
    np.testing.assert_array_equal(data, np.full((2, *ROW), 7.0, np.float32))
