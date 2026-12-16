"""Native HDF5 reader against the h5py oracle: bit-exact data, the record dict, planted violations.

Every layout the loader meets is covered under both superblock generations (libver earliest and
latest, which switch the chunk index from a v1 B-tree to fixed/extensible arrays and v2 B-trees):
fastMRI-style contiguous, the released M4Raw column chunks (gzip 4), the rechunked one-chunk-per-
slice tree (gzip 1 + shuffle), edge chunks and never-written chunks. Anything the native reader
cannot read exactly must raise, never return approximate data, and a corrupt file must surface as
a Python exception rather than abort the interpreter.
"""

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

LIBVERS = ("earliest", "latest")
LAYOUTS = {
    "contiguous": {},
    "column_gzip4": {"chunks": (6, 3, 10, 1), "compression": "gzip", "compression_opts": 4},
    "slice_gzip1_shuffle": {
        "chunks": (1, 3, 10, 12),
        "compression": "gzip",
        "compression_opts": 1,
        "shuffle": True,
    },
    "edge_chunks": {"chunks": (4, 2, 3, 5), "compression": "gzip", "shuffle": True},
    "chunked_raw": {"chunks": (2, 3, 10, 12)},
}
SELECTIONS = [
    None,
    -1,
    (-6, -2),
    (),
    0,
    5,
    (slice(1, 4),),
    (2, 1),
    (Ellipsis, slice(3, 9)),
    (1, Ellipsis, 0),
    (slice(None), slice(0, 2), slice(4, 10), slice(1, 12)),
    (slice(3, 3),),
]
SHAPE = (6, 3, 10, 12)


def _data(dtype, shape=SHAPE, seed=0):
    r = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "c":
        return (r.standard_normal(shape) + 1j * r.standard_normal(shape)).astype(dtype)
    if np.dtype(dtype).kind == "b":
        return r.random(shape) > 0.5
    if np.dtype(dtype).kind == "f":
        return r.standard_normal(shape).astype(dtype)
    info = np.iinfo(dtype)
    return r.integers(info.min, info.max, shape, dtype=dtype, endpoint=True)


def _write(path, data, libver="earliest", **kw):
    with h5py.File(path, "w", libver=libver) as f:
        f.create_dataset("kspace", data=data, **kw)
    return path


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _oracle(path, sel, key="kspace"):
    with h5py.File(path, "r") as f:
        return f[key][()] if sel is None else f[key][sel]


@pytest.mark.parametrize("libver", LIBVERS)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", ["complex64", "complex128", "float32", "int16", "uint8", "bool"])
def test_bit_exact_against_h5py(tmp_path, libver, layout, dtype):
    path = _write(tmp_path / "k.h5", _data(dtype), libver, **LAYOUTS[layout])
    for sel in SELECTIONS:
        got, rec = native.read_hdf5(path, "kspace", sel)
        assert _same(got, _oracle(path, sel)), f"{layout}/{libver}/{dtype} selection {sel!r}"
    assert rec["shape_on_disk"] == SHAPE and rec["disk_dtype"] == np.dtype(dtype)


@pytest.mark.parametrize("libver", LIBVERS)
def test_read_into_matches_and_returns_the_record(tmp_path, libver):
    path = _write(tmp_path / "k.h5", _data("complex64"), libver, **LAYOUTS["slice_gzip1_shuffle"])
    for s in range(SHAPE[0]):
        out = np.full(SHAPE[1:], np.nan, np.complex64)
        rec = native.read_hdf5_into(path, "kspace", out, s)
        assert _same(out, _oracle(path, s))
    assert rec["key"] == "/kspace" and rec["source_format"] == "hdf5"
    assert rec["affine"] is None and rec["scaling_applied"] is False


def test_unwritten_chunks_read_as_the_fill_value(tmp_path):
    path = tmp_path / "sparse.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("kspace", shape=(8, 8), chunks=(3, 3), dtype="f4", fillvalue=-2.5)
        ds[0:3, 0:3] = 1.0
        f.create_dataset("empty", shape=(4,), dtype="i2")
    assert _same(native.read_hdf5(path, "kspace")[0], _oracle(path, None))
    assert _same(native.read_hdf5(path, "empty")[0], _oracle(path, None, "empty"))


def test_compact_and_scalar_datasets(tmp_path):
    path = tmp_path / "c.h5"
    with h5py.File(path, "w") as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_layout(h5py.h5d.COMPACT)
        space = h5py.h5s.create_simple((4, 5))
        h5py.h5d.create(f.id, b"compact", h5py.h5t.NATIVE_FLOAT, space, dcpl).write(
            h5py.h5s.ALL, h5py.h5s.ALL, np.arange(20, dtype="f4").reshape(4, 5)
        )
        f["scalar"] = np.float64(3.25)
    assert _same(
        native.read_hdf5(path, "compact", (slice(1, 3),))[0],
        _oracle(path, (slice(1, 3),), "compact"),
    )
    assert _same(native.read_hdf5(path, "scalar")[0], _oracle(path, (), "scalar"))


def test_record_attrs_match_h5py(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("kspace", data=_data("complex64", (2, 3)))
        ds.attrs["norm"] = 1.5
        ds.attrs["count"] = np.int32(-7)
        ds.attrs["padding"] = np.array([3, 4], dtype="u2")
        ds.attrs["vlen"] = "AXT2"
        ds.attrs["fixed"] = np.bytes_(b"FLAIR")
        ds.attrs["names"] = ["a", "bc"]
        f.attrs["acquisition"] = "CORPD_FBK"
        f.attrs["max"] = 0.00042
        f.create_dataset("other", data=[1])
    rec = native.read_hdf5(path, "kspace")[1]
    with h5py.File(path, "r") as f:
        want, file_want = dict(f["kspace"].attrs), dict(f.attrs)
    assert set(rec["h5_attrs"]) == set(want) and rec["file_attrs"] == file_want
    for k, v in want.items():
        got = rec["h5_attrs"][k]
        if isinstance(v, np.ndarray) and v.dtype.kind != "O":
            assert _same(got, v), k
        else:
            assert got == (list(v) if isinstance(v, np.ndarray) else v), k


def test_dataset_lookup_follows_readers_hdf5(tmp_path):
    one = _write(tmp_path / "one.h5", _data("float32", (3,)))
    assert native.read_hdf5(one)[1]["key"] == "/kspace"
    with h5py.File(tmp_path / "two.h5", "w") as f:
        f["a"] = [1.0]
        f.create_group("g")["b"] = [2.0]
    with pytest.raises(ValueError, match="holds datasets"):
        native.read_hdf5(tmp_path / "two.h5")
    assert _same(
        native.read_hdf5(tmp_path / "two.h5", "g/b")[0], _oracle(tmp_path / "two.h5", None, "g/b")
    )
    with pytest.raises(KeyError, match=r"no dataset .*missing"):
        native.read_hdf5(one, "missing")


@pytest.mark.parametrize(
    ("sel", "exc", "match"),
    [
        (-7, IndexError, r"\[-6, 6\)"),
        (6, IndexError, "6 entries"),
        ((0, 0, 0, 0, 0), IndexError, "too many"),
        ((slice(0, 6, 2),), ValueError, "unit-step"),
        ((Ellipsis, Ellipsis), IndexError, "single ellipsis"),
        ((True,), TypeError, "int or a slice"),
        ("x", TypeError, "int or a slice"),
    ],
)
def test_planted_selection_violations_raise(tmp_path, sel, exc, match):
    path = _write(tmp_path / "k.h5", _data("float32"))
    with pytest.raises(exc, match=match):
        native.read_hdf5(path, "kspace", sel)


def test_planted_out_violations_raise(tmp_path):
    path = _write(tmp_path / "k.h5", _data("complex64"))
    bad = {
        "shape": np.empty((3, 10, 11), np.complex64),
        "dtype": np.empty((3, 10, 12), np.complex128),
        "layout": np.empty((3, 12, 10), np.complex64).transpose(0, 2, 1),
        "readonly": np.empty((3, 10, 12), np.complex64),
    }
    bad["readonly"].flags.writeable = False
    for name, out in bad.items():
        with pytest.raises(ValueError):
            native.read_hdf5_into(path, "kspace", out, 0)
            pytest.fail(f"out with wrong {name} was accepted")


def _compound(path, fields):
    dt = np.dtype(fields)
    with h5py.File(path, "w") as f:
        f.create_dataset("kspace", data=np.zeros(4, dt))
    return path


@pytest.mark.parametrize(
    "planted",
    [
        lambda p: _compound(p, [("i", "<f4"), ("r", "<f4")]),
        lambda p: _compound(p, [("r", "<i4"), ("i", "<i4")]),
        lambda p: _compound(p, [("r", "<f4"), ("i", "<f8")]),
        lambda p: _write(p, np.zeros(4, ">f4")),
        lambda p: _write(p, np.array([b"abc"])),
        lambda p: _write(p, np.zeros((8, 8), "f4"), chunks=(4, 4), compression="lzf"),
        lambda p: _write(p, np.zeros((8, 8), "f4"), chunks=(4, 4), fletcher32=True),
        lambda p: _write(p, np.zeros((8, 8), "i4"), chunks=(4, 4), scaleoffset=0),
    ],
    ids=[
        "swapped_ir",
        "int_compound",
        "mixed_widths",
        "big_endian",
        "fixed_string",
        "lzf",
        "fletcher32",
        "scaleoffset",
    ],
)
def test_planted_unsupported_types_and_filters_raise(tmp_path, planted):
    path = planted(tmp_path / "p.h5")
    with pytest.raises(NotImplementedError, match="native hdf5 reader"):
        native.read_hdf5(path, "kspace")


def test_hdf5_native_complex_raises_when_h5py_can_write_it(tmp_path):
    if not getattr(h5py.h5t, "COMPLEX_IEEE_F32LE", None):
        pytest.skip("this h5py/HDF5 build has no native complex class")
    path = tmp_path / "nc.h5"
    with h5py.File(path, "w") as f:
        space = h5py.h5s.create_simple((4,))
        h5py.h5d.create(f.id, b"kspace", h5py.h5t.COMPLEX_IEEE_F32LE, space)
    # hdf5-reader does not list an object whose datatype class it cannot parse, so this is a
    # KeyError rather than NotImplementedError; either way it raises and never misreads.
    with pytest.raises((KeyError, NotImplementedError)):
        native.read_hdf5(path, "kspace")


@pytest.mark.parametrize("rows", [2, 70, 700])
def test_extensible_array_index_reads_like_h5py(tmp_path, rows):
    path = _write(
        tmp_path / "ea.h5",
        _data("float32", (rows, 3, 4, 5)),
        "latest",
        chunks=(1, 3, 4, 5),
        maxshape=(None, 3, 4, 5),
    )
    got, _ = native.read_hdf5(path, "kspace")
    assert _same(got, _oracle(path, None))


def test_planted_extensible_array_index_block_corruption_raises(tmp_path):
    path = _write(
        tmp_path / "ea.h5",
        _data("float32", (4, 3, 4, 5)),
        "latest",
        chunks=(1, 3, 4, 5),
        maxshape=(None, 3, 4, 5),
    )
    raw = bytearray(open(path, "rb").read())
    at = raw.index(b"EAIB")
    raw[at + 7] ^= 0xFF
    open(path, "wb").write(raw)
    with pytest.raises(OSError, match="checksum"):
        native.read_hdf5(path, "kspace", 0)


def _never_filled(path):
    """A 4x4 float32 dataset in 2x2 chunks with fill_time=never; only the first chunk is written."""
    with h5py.File(path, "w") as f:
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_chunk((2, 2))
        dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
        dcpl.set_fill_value(np.array(5.0, dtype="f4"))
        space = h5py.h5s.create_simple((4, 4))
        h5py.h5d.create(f.id, b"x", h5py.h5t.NATIVE_FLOAT, space, dcpl)
        f["x"][0:2, 0:2] = 1.0


def test_unwritten_chunks_under_fill_time_never_raise_instead_of_returning_the_fill_value(tmp_path):
    path = tmp_path / "never.h5"
    _never_filled(path)
    written, _ = native.read_hdf5(str(path), "x", (slice(0, 2), slice(0, 2)))
    np.testing.assert_array_equal(written, np.ones((2, 2), dtype="f4"))
    # h5py leaves the caller's buffer untouched there, so no value is the right one to return.
    with pytest.raises(NotImplementedError, match="fill_time=never"):
        native.read_hdf5(str(path), "x")


def test_numpy_integer_indices_select_like_python_ints(tmp_path):
    path = tmp_path / "k.h5"
    data = np.arange(24, dtype="f4").reshape(4, 6)
    with h5py.File(path, "w") as f:
        f.create_dataset("k", data=data)
    for index in (np.int64(1), (np.int64(1),), (np.int32(-1), slice(None))):
        got, _ = native.read_hdf5(str(path), "k", index)
        np.testing.assert_array_equal(got, data[index])
