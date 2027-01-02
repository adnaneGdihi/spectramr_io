"""``write_npy`` against ``numpy.save``: byte-identical files (level 2) for every numeric dtype
and layout, read back by numpy and by the Rust reader, published atomically."""

import io
import os

import numpy as np
import pytest
from _writer_checks import DTYPES, assert_releases_the_gil, failing_write, layouts

native = pytest.importorskip("spectramr_io", reason="build it first")


def _numpy_bytes(a) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a)
    return buf.getvalue()


@pytest.mark.parametrize("dtype", DTYPES)
def test_bytes_equal_numpy_save_for_every_layout(tmp_path, dtype):
    for name, a in layouts(dtype).items():
        path = tmp_path / f"{name}.npy"
        native.write_npy(path, a)
        assert path.read_bytes() == _numpy_bytes(a), name
        back = np.load(path)
        assert back.dtype == a.dtype and back.shape == a.shape
        assert back.tobytes() == np.ascontiguousarray(a).tobytes(), name
        got, attrs = native.read_npy(path)
        assert got.dtype == a.dtype.newbyteorder("=")
        assert got.tobytes() == np.ascontiguousarray(a, a.dtype.newbyteorder("=")).tobytes()
        assert attrs["shape_on_disk"] == a.shape


def test_a_large_strided_array_crosses_the_gather_chunk(tmp_path):
    a = np.arange(2 * 700 * 1100, dtype=np.float32).reshape(700, 2, 1100)[:, 1, ::-1]
    native.write_npy(tmp_path / "big.npy", a)
    assert (tmp_path / "big.npy").read_bytes() == _numpy_bytes(a)


@pytest.mark.parametrize(
    "bad",
    [np.array([object(), 1], dtype=object), np.zeros(2, "M8[s]")],
    ids=["object", "datetime"],
)
def test_an_array_that_is_neither_numbers_nor_text_raises(tmp_path, bad):
    with pytest.raises(TypeError, match="numeric"):
        native.write_npy(tmp_path / "x.npy", bad)
    assert not list(tmp_path.iterdir())


def test_not_an_array_raises_type_error(tmp_path):
    with pytest.raises(TypeError, match="numpy array"):
        native.write_npy(tmp_path / "x.npy", [1, 2])


def test_unwritable_destination_raises_os_error(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(OSError):
        native.write_npy(blocker / "x.npy", np.zeros(3))
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("running as a user that ignores directory permissions")
        with pytest.raises(OSError):
            native.write_npy(locked / "x.npy", np.zeros(3))
    finally:
        locked.chmod(0o700)


def test_a_failure_mid_write_leaves_the_old_file_and_no_temp(tmp_path):
    dest = tmp_path / "out.npy"
    np.save(dest, np.zeros(3))
    old = dest.read_bytes()
    call = "native.write_npy(dest, np.ones(1 << 20))"
    done = failing_write(call, str(dest), 1 << 20)
    assert "OSError" in done.stdout, done.stdout + done.stderr
    assert dest.read_bytes() == old
    assert [p.name for p in tmp_path.iterdir()] == ["out.npy"]


def test_atomic_creates_missing_parents_like_the_owner(tmp_path):
    native.write_npy(tmp_path / "a" / "b" / "x.npy", np.arange(3))
    assert np.load(tmp_path / "a" / "b" / "x.npy").tolist() == [0, 1, 2]


def test_call_releases_the_gil(tmp_path):
    a = np.ones((4096, 4096), np.float64)[:, ::2]
    assert_releases_the_gil(lambda: native.write_npy(tmp_path / "g.npy", a))


@pytest.mark.parametrize("dtype", ["<U3", ">U3", "S2"])
def test_text_is_written_as_numpy_writes_it(tmp_path, dtype):
    a = np.array([["a", "b2", ""], ["xyz", "q", "zz"]]).astype(dtype)
    for i, part in enumerate([a, a[:, ::2], a.T, a[1, 0:1], a[:0], np.array(a[0, 1])]):
        native.write_npy(tmp_path / f"{i}.npy", part)
        assert (tmp_path / f"{i}.npy").read_bytes() == _numpy_bytes(part)
