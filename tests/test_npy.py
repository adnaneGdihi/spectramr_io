"""Native .npy/.npz reader against numpy's own ``np.load``: bit-exact values, dtype, memory order.

Every file is written by numpy in the test, so the golden is numpy's read of the same bytes. The
returned array is native-endian (torch has no other byte order); ``disk_dtype`` keeps the stored
one. Object arrays and dtypes without an exact native element type must raise, never fall back.
"""

import os

import numpy as np
import pytest

native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

DTYPES = ["?", "i1", "u1", "<i2", ">i2", "<u2", ">u4", "<i8", ">u8", "<f4", ">f4", ">f8"]
DTYPES += ["<f2", ">f2", "<c8", ">c8", "<c16", ">c16"]
SELECTIONS = [None, (), 1, -1, (Ellipsis, 2), (slice(None, None, -1), 0), (slice(1, 3), Ellipsis)]
# Short runs that span several 64 KiB read windows of a (64, 48, 40) array, either direction.
WINDOWED = [
    (Ellipsis, 3),
    (slice(None), 5, slice(None, None, 3)),
    (slice(None, None, 7), Ellipsis, 1),
    (Ellipsis, slice(None, None, -1)),
    (slice(None, None, -1), Ellipsis, 2),
]


def _data(dtype, shape=(3, 4, 5)) -> np.ndarray:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape) * 100
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def _same(got: np.ndarray, want: np.ndarray) -> None:
    """Same shape, the stored dtype in native byte order, and bit-identical values."""
    assert got.dtype == want.dtype.newbyteorder("=")
    assert got.dtype.isnative
    assert got.shape == want.shape
    assert got.tobytes() == want.astype(got.dtype).tobytes()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("order", ["C", "F"])
def test_npy_matches_np_load(tmp_path, dtype, order):
    want = np.asarray(_data(dtype), order=order)
    path = tmp_path / "a.npy"
    np.save(path, want)
    got, attrs = native.read_npy(str(path))
    oracle = np.load(path)
    _same(got, oracle)
    assert (got.flags.c_contiguous, got.flags.f_contiguous) == (
        oracle.flags.c_contiguous,
        oracle.flags.f_contiguous,
    )
    assert attrs["disk_dtype"] == np.dtype(dtype)
    assert attrs["shape_on_disk"] == want.shape
    assert attrs["source_format"] == "npy"


@pytest.mark.parametrize("sel", SELECTIONS, ids=str)
@pytest.mark.parametrize("order", ["C", "F"])
def test_selections_match_numpy_indexing(tmp_path, sel, order):
    want = np.asarray(_data(">i4"), order=order)
    path = tmp_path / "s.npy"
    np.save(path, want)
    got, _ = native.read_npy(str(path), None, sel)
    oracle = np.load(path, mmap_mode="r")
    _same(got, np.asarray(oracle[sel] if sel is not None else oracle))


@pytest.mark.parametrize("sel", WINDOWED, ids=str)
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", ["<f4", ">c8"])
def test_short_runs_across_read_windows_match_numpy(tmp_path, sel, order, dtype):
    want = np.asarray(_data(dtype, (64, 48, 40)), order=order)
    path = tmp_path / "w.npy"
    np.save(path, want)
    got, _ = native.read_npy(str(path), None, sel)
    _same(got, want[sel])


def _io() -> dict[str, int]:
    with open("/proc/self/io") as f:
        return {k: int(v) for k, v in (line.split(":") for line in f)}


# (shape, selection, bytes read per byte delivered, read syscalls at most): sparse near pairs,
# descending pairs, and a dense stride whose windows must stay (65,540 reads without them).
READ_VOLUME = [
    ((4096, 2, 512), (slice(None, None, 100), slice(None), 0), 4, 200),
    ((4096, 2, 512), (slice(None, None, -1), slice(None), 0), 4, 8300),
    ((256, 256, 16), (Ellipsis, 5), 16, 200),
]


@pytest.mark.skipif(not os.path.exists("/proc/self/io"), reason="needs /proc/self/io")
@pytest.mark.parametrize(("shape", "sel", "ratio", "max_reads"), READ_VOLUME, ids=str)
def test_short_runs_read_little_more_than_they_deliver(tmp_path, shape, sel, ratio, max_reads):
    want = _data("<f4", shape)
    path = tmp_path / "v.npy"
    np.save(path, want)
    before = _io()
    got, _ = native.read_npy(str(path), None, sel)
    after = _io()
    _same(got, want[sel])
    read, calls = after["rchar"] - before["rchar"], after["syscr"] - before["syscr"]
    # The header, the delivered bytes with their gaps, and one 64 KiB window of slack.
    assert read <= 4096 + ratio * got.nbytes + (64 << 10), (read, got.nbytes)
    assert calls <= max_reads, calls


@pytest.mark.parametrize("version", [(1, 0), (2, 0), (3, 0)])
def test_every_format_version(tmp_path, version):
    want = _data("<f4")
    path = tmp_path / "v.npy"
    with open(path, "wb") as fh:
        np.lib.format.write_array(fh, want, version=version)
    _same(native.read_npy(str(path))[0], np.load(path))


def test_scalar_and_empty_arrays(tmp_path):
    for name, want in {"s": np.float64(3.5), "e": np.zeros((0, 4), "<i2")}.items():
        path = tmp_path / f"{name}.npy"
        np.save(path, want)
        _same(native.read_npy(str(path))[0], np.load(path))


@pytest.mark.parametrize("compressed", [False, True])
def test_npz_members_match_np_load(tmp_path, compressed):
    arrays = {"kspace": _data("<c8"), "mask": _data("?", (4, 5)), "big": _data(">f8")}
    path = tmp_path / "z.npz"
    (np.savez_compressed if compressed else np.savez)(path, **arrays)
    with np.load(path) as oracle:
        for key in arrays:
            got, attrs = native.read_npy(str(path), key)
            _same(got, oracle[key])
            assert attrs["key"] == key
        got, _ = native.read_npy(str(path), "kspace.npy", (1, slice(0, 2)))
        _same(got, oracle["kspace"][1, 0:2])


def test_into_a_caller_buffer(tmp_path):
    want = _data("<f4")
    path = tmp_path / "i.npy"
    np.save(path, want)
    out = np.zeros((4, 5), np.float32)
    attrs = native.read_npy_into(str(path), None, out, 2)
    np.testing.assert_array_equal(out, want[2])
    assert attrs["shape_on_disk"] == want.shape
    with pytest.raises(ValueError, match="out must be"):
        native.read_npy_into(str(path), None, np.zeros((4, 5), np.float64), 2)


def test_planted_violations_raise(tmp_path):
    np.save(tmp_path / "o.npy", np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(NotImplementedError, match="pickle"):
        native.read_npy(str(tmp_path / "o.npy"))
    for dtype, feature in [("<f16", "longdouble"), ("<M8[s]", "datetime")]:
        np.save(tmp_path / "x.npy", np.zeros(3, dtype))
        with pytest.raises(NotImplementedError, match=feature):
            native.read_npy(str(tmp_path / "x.npy"))
    np.save(tmp_path / "r.npy", np.zeros(3, [("a", "<i4"), ("b", "<f4")]))
    with pytest.raises(NotImplementedError, match="structured"):
        native.read_npy(str(tmp_path / "r.npy"))
    np.savez(tmp_path / "two.npz", a=np.zeros(2), b=np.ones(2))
    with pytest.raises(ValueError, match="holds arrays"):
        native.read_npy(str(tmp_path / "two.npz"))
    with pytest.raises(KeyError, match="no array"):
        native.read_npy(str(tmp_path / "two.npz"), "c")
    good = tmp_path / "t.npy"
    np.save(good, _data("<f8"))
    (tmp_path / "cut.npy").write_bytes(good.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated"):
        native.read_npy(str(tmp_path / "cut.npy"))
    with pytest.raises(IndexError):
        native.read_npy(str(good), None, 3)
    with pytest.raises(ValueError, match="key="):
        native.read_npy(str(good), "a")


@pytest.mark.parametrize("dtype", ["<U3", ">U3", "S2", "<U1"])
@pytest.mark.parametrize("sel", [None, 1, slice(None, None, 2)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_text_is_read_as_numpy_reads_it(tmp_path, dtype, sel, order):
    want = np.array([["a", "b2", ""], ["xyz", "q", "zz"]]).astype(dtype, order=order)
    np.save(tmp_path / "s.npy", want)
    np.savez_compressed(tmp_path / "s.npz", s=want, e=want[:0], z=want[0, 1])
    got, attrs = native.read_npy(str(tmp_path / "s.npy"), selector=sel)
    assert got.dtype == want.dtype.newbyteorder("=") and attrs["shape_on_disk"] == (2, 3)
    np.testing.assert_array_equal(got, want if sel is None else want[sel])
    for key, part in (("s", want), ("e", want[:0]), ("z", want[0, 1])):
        got = native.read_npy(str(tmp_path / "s.npz"), key)[0]
        assert got.shape == part.shape
        np.testing.assert_array_equal(got, part)


def test_text_is_refused_where_numbers_are_read(tmp_path):
    np.save(tmp_path / "s.npy", np.array(["a", "bc"]))
    with pytest.raises(NotImplementedError, match="unicode"):
        native.read_npy_into(str(tmp_path / "s.npy"), None, np.zeros((2, 2), np.uint32))
