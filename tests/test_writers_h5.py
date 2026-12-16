"""``write_h5`` against h5py's ``create_dataset`` and ``attrs[k] = str``: h5py and the Rust
reader read back every array bitwise with its dtype; each dataset's datatype encodes to the bytes
h5py's own file holds; chunk shape, filters (ids, flags, client data), fill value and the
attribute string type match an h5py-written oracle. The files differ in layout (superblock v2
with compact links here, v0 with symbol tables in h5py) and in the deflate stream."""

import h5py
import numpy as np
import pytest
from _writer_checks import DTYPES, assert_releases_the_gil, failing_write, layouts, values

native = pytest.importorskip("spectramr_io", reason="build it first")

OPTIONS = {
    "contiguous": {},
    "gzip1": {"compression": "gzip", "compression_opts": 1},
    "gzip_shuffle": {"compression": "gzip", "compression_opts": 1, "shuffle": True},
    "shuffle": {"shuffle": True},
    "guessed": {"chunks": True},
}


def _oracle(path, arrays, attrs=None, **opts):
    chunks = opts.pop("chunks", None)
    with h5py.File(path, "w") as f:
        for k, a in arrays.items():
            c = chunks.get(k) if isinstance(chunks, dict) else chunks
            f.create_dataset(k, data=a, chunks=c, **opts)
        for k, v in (attrs or {}).items():
            f.attrs[k] = v


def _plists(d):
    p = d.id.get_create_plist()
    filters = [p.get_filter(i)[:3] for i in range(p.get_nfilters())]
    return (d.chunks, filters, p.get_fill_time(), p.get_alloc_time(), p.fill_value_defined())


def _assert_like_h5py(tmp_path, arrays, attrs=None, **opts):
    mine, theirs = tmp_path / "native.h5", tmp_path / "h5py.h5"
    native.write_h5(mine, arrays, attrs=attrs, **opts)
    _oracle(theirs, arrays, attrs, **dict(opts))
    with h5py.File(mine) as m, h5py.File(theirs) as t:
        assert list(m) == list(t)
        for k, a in arrays.items():
            assert m[k].dtype == a.dtype and m[k].shape == a.shape
            assert m[k][()].tobytes() == np.ascontiguousarray(a).tobytes()
            assert m[k].id.get_type().encode() == t[k].id.get_type().encode()
            assert _plists(m[k]) == _plists(t[k])
            assert (m[k].compression, m[k].compression_opts, m[k].shuffle) == (
                t[k].compression,
                t[k].compression_opts,
                t[k].shuffle,
            )
        assert sorted(m.attrs) == sorted(t.attrs)
        for k in m.attrs:
            mv, tv = m.attrs[k], t.attrs[k]
            assert type(mv) is type(tv) and np.shape(mv) == np.shape(tv)
            assert np.asarray(mv).tobytes() == np.asarray(tv).tobytes() or mv == tv
            mt, tt = m.attrs.get_id(k).get_type(), t.attrs.get_id(k).get_type()
            if isinstance(mt, h5py.h5t.TypeStringID):
                assert (mt.is_variable_str(), mt.get_cset()) == (
                    tt.is_variable_str(),
                    tt.get_cset(),
                )
            else:
                assert mt.encode() == tt.encode()
            assert m.attrs.get_id(k).shape == t.attrs.get_id(k).shape
    for k, a in arrays.items():
        if a.size and a.dtype.byteorder != ">":  # the native reader reads little-endian only
            got, _ = native.read_hdf5(mine, dataset=k)
            assert got.dtype == a.dtype and got.tobytes() == np.ascontiguousarray(a).tobytes()


@pytest.mark.parametrize("option", list(OPTIONS))
@pytest.mark.parametrize("dtype", DTYPES)
def test_every_dtype_and_layout_reads_back_as_h5py_writes_it(tmp_path, dtype, option):
    opts = OPTIONS[option]
    arrays = layouts(dtype)
    if opts:
        arrays.pop("scalar")  # h5py: "Chunks not allowed for scalar datasets."
    _assert_like_h5py(tmp_path, arrays, **opts)


def test_the_kspace_export_volume_matches_the_owner(tmp_path):
    from spectramr.data.writers.kspace_export import read_kspace_volume, write_kspace_volume

    shape = (4, 64, 48, 3)
    pred = values(shape, "c8", 1)
    target = values(shape, "c8", 2)
    mask = (values(shape[1:], "u1", 3) % 2).astype(np.uint8)
    attrs = {"rung": "R8", "file_id": "file_brain_001", "applied": '{"a": 1}', "empty": ""}
    write_kspace_volume(tmp_path / "owner.h5", pred, target, mask, attrs)
    arrays = {"pred": pred, "target": target, "mask": mask}
    native.write_h5(
        tmp_path / "plane.h5", arrays, compression="gzip", compression_opts=1, attrs=attrs
    )
    owner, plane = (
        read_kspace_volume(tmp_path / "owner.h5"),
        read_kspace_volume(tmp_path / "plane.h5"),
    )
    for k in arrays:
        assert plane[k].dtype == owner[k].dtype and plane[k].tobytes() == owner[k].tobytes()
    _assert_like_h5py(tmp_path, arrays, attrs, compression="gzip", compression_opts=1)


def test_slice_chunks_with_shuffle_as_the_layout_helper_gives(tmp_path):
    from spectramr.data.h5_kspace_layout import slice_chunked_kwargs

    a = values((5, 8, 33, 17), "c8")
    kw = slice_chunked_kwargs(a.shape)
    chunks = {"kspace": kw.pop("chunks")}
    _assert_like_h5py(tmp_path, {"kspace": a}, chunks=chunks, **kw)


@pytest.mark.parametrize("shape,chunks", [((130, 70), (1, 1)), ((300, 33), (7, 5))])
def test_multi_level_chunk_trees_serve_random_reads(tmp_path, shape, chunks):
    a = values(shape, "f4")
    path = tmp_path / "t.h5"
    native.write_h5(path, {"x": a}, chunks={"x": chunks}, compression="gzip", compression_opts=0)
    r = np.random.default_rng(0)
    with h5py.File(path) as f:
        assert f["x"][()].tobytes() == a.tobytes()
        for _ in range(50):
            i, j = r.integers(0, shape[0]), r.integers(0, shape[1])
            assert f["x"][i, j].tobytes() == a[i, j].tobytes()
            assert f["x"][i:, j : j + 3].tobytes() == a[i:, j : j + 3].tobytes()


def test_data_past_the_stream_buffer_and_chunk_grid_reads_back(tmp_path):
    a = values((3, 700, 701), "f8")
    _assert_like_h5py(tmp_path, {"big": a})
    _assert_like_h5py(tmp_path, {"big": a}, compression="gzip", compression_opts=1, shuffle=True)


@pytest.mark.parametrize(
    "call,exc",
    [
        (
            lambda p: native.write_h5(p, {"a": np.zeros(1)}, attrs={"n": np.zeros(2, ">f4")}),
            ValueError,
        ),
        (lambda p: native.write_h5(p, {"a/": np.zeros(2)}), ValueError),
        (lambda p: native.write_h5(p, {"/": np.zeros(2)}), ValueError),
        (lambda p: native.write_h5(p, {"a": np.zeros(2), "a/b": np.zeros(2)}), TypeError),
        (lambda p: native.write_h5(p, {"a/b": np.zeros(2), "/a//b": np.zeros(2)}), ValueError),
        (lambda p: native.write_h5(p, {"a": np.zeros(2)}, compression="lzf"), ValueError),
        (lambda p: native.write_h5(p, {"a": np.zeros(2)}, compression_opts=1), TypeError),
        (
            lambda p: native.write_h5(
                p, {"a": np.zeros(2)}, compression="gzip", compression_opts=10
            ),
            ValueError,
        ),
        (lambda p: native.write_h5(p, {"a": np.zeros(2)}, chunks={"a": (3,)}), ValueError),
        (lambda p: native.write_h5(p, {"a": np.zeros(2)}, chunks={"b": (1,)}), ValueError),
        (lambda p: native.write_h5(p, {"a": np.zeros(2)}, chunks=False), ValueError),
        (lambda p: native.write_h5(p, {"a": np.asarray(np.float32(1))}, chunks=True), ValueError),
        (lambda p: native.write_h5(p, {"a": np.zeros(2)}, attrs={"n": None}), TypeError),
        (lambda p: native.write_h5(p, {"a": np.zeros(2)}, attrs={"n": np.str_("s")}), TypeError),
        (lambda p: native.write_h5(p, {"a": np.zeros(2)}, attrs={"n": 2**70}), TypeError),
        (lambda p: native.write_h5(p, {"a": np.zeros(2, object)}), TypeError),
    ],
)
def test_refused_requests_raise_and_write_nothing(tmp_path, call, exc):
    with pytest.raises(exc):
        call(tmp_path / "sub" / "x.h5")
    assert not list(tmp_path.iterdir())


def test_unwritable_destination_raises_os_error(tmp_path):
    (tmp_path / "file").write_text("x")
    with pytest.raises(OSError):
        native.write_h5(tmp_path / "file" / "x.h5", {"a": np.zeros(2)})


def test_a_failure_mid_write_leaves_no_partial_file(tmp_path):
    dest = tmp_path / "f.h5"
    call = "native.write_h5(dest, {'a': np.random.rand(1 << 18)})"
    done = failing_write(call, str(dest), 1 << 20)
    assert "OSError" in done.stdout, done.stdout + done.stderr
    assert not list(tmp_path.iterdir())


def test_call_releases_the_gil(tmp_path):
    a = np.ones((64, 256, 256), np.complex64)
    assert_releases_the_gil(
        lambda: native.write_h5(tmp_path / "g.h5", {"k": a}, compression="gzip", compression_opts=1)
    )


def test_many_attributes_and_a_value_past_64_kib_read_back(tmp_path):
    attrs = {f"provenance_{i:02d}": f"value {i} é" for i in range(40)}
    attrs["applied"] = '{"k": "' + "x" * (70 << 10) + '"}'
    _assert_like_h5py(tmp_path, {"a": np.arange(6, dtype="f4")}, attrs)
    with h5py.File(tmp_path / "native.h5") as f:
        assert len(f.attrs) == 41 and f.attrs["applied"] == attrs["applied"]


def test_guessed_chunks_equal_h5py_over_random_shapes(tmp_path):
    r = np.random.default_rng(7)
    arrays = {}
    while len(arrays) < 150:
        dtype = np.dtype(["u1", "i2", "f4", "f8", "c16"][len(arrays) % 5])
        shape = tuple(int(n) for n in r.integers(0, 300, r.integers(1, 5)))
        if np.prod(shape) * dtype.itemsize <= 4 << 20:  # zero strides, but every chunk is written
            arrays[f"d{len(arrays)}"] = np.broadcast_to(np.zeros((), dtype), shape)
    native.write_h5(tmp_path / "n.h5", arrays, compression="gzip", compression_opts=1)
    with h5py.File(tmp_path / "n.h5") as n, h5py.File(tmp_path / "o.h5", "w") as o:
        for k, a in arrays.items():
            d = o.create_dataset(k, shape=a.shape, dtype=a.dtype, compression="gzip")
            assert n[k].chunks == d.chunks, (k, a.shape, a.dtype)


def test_slashed_names_create_the_groups_h5py_creates(tmp_path):
    z = np.arange(4, dtype="f4")
    arrays = {"a/b": z, "/a//c": z * 2, "d": z, "e/f/g": z.astype(">i2")}
    _assert_like_h5py(tmp_path, arrays, {"x/y": "v"})
    with h5py.File(tmp_path / "native.h5") as m, h5py.File(tmp_path / "h5py.h5") as t:
        walk = lambda f: sorted((n, type(o).__name__) for n, o in _items(f))  # noqa: E731
        assert walk(m) == walk(t)


def _items(f):
    out = []
    f.visititems(lambda n, o: out.append((n, o)))
    return out


def test_attributes_of_every_h5py_type_read_back_as_h5py_writes_them(tmp_path):
    attrs = {
        "s": "text é",
        "b": b"bytes",
        "i": 3,
        "f": 2.5,
        "t": True,
        "i16": np.int16(-4),
        "c": np.complex64(1 + 2j),
        "arr": np.arange(6).reshape(2, 3),
        "list": [1.5, 2.0],
        "u8": np.array([1, 2], np.uint8),
        "bools": np.array([True, False]),
    }
    _assert_like_h5py(tmp_path, {"a": np.zeros(2)}, attrs)


@pytest.mark.parametrize(
    ("arrays", "attrs", "match"),
    [
        ({"a/" * 200_000 + "x": np.zeros(1)}, {}, "path components"),  # was a stack overflow
        ({"k\0x": np.zeros(1)}, {}, "NUL"),  # h5py silently writes "k"
        ({"a": np.zeros(1)}, {"a\0b": 1}, "NUL"),
        ({"a": np.zeros(1)}, {"": 1}, "empty"),
        ({"a": np.zeros(1)}, {"r": np.zeros((1,) * 33)}, "rank 33"),
    ],
)
def test_names_ranks_and_heap_counts_past_the_format_raise(tmp_path, arrays, attrs, match):
    with pytest.raises(ValueError, match=match):
        native.write_h5(tmp_path / "x.h5", arrays, attrs=attrs)
    assert not list(tmp_path.iterdir())


def test_more_string_attributes_than_one_heap_collection_hold_are_written(tmp_path):
    # One global-heap collection holds 65534 objects; the writer lays out as many as needed.
    attrs = {f"t{i}": f"v{i}" for i in range(65_535)}
    native.write_h5(tmp_path / "x.h5", {"a": np.zeros(1)}, attrs=attrs)
    with h5py.File(tmp_path / "x.h5") as f:
        assert len(f.attrs) == 65_535 and f.attrs["t65534"] == "v65534" and f.attrs["t0"] == "v0"


@pytest.mark.parametrize("chunked", [False, True])
def test_the_bytes_do_not_depend_on_the_thread_count(tmp_path, chunked):
    import os

    r = np.random.default_rng(0)
    k = (r.standard_normal((4, 32, 24, 6)) + 1j * r.standard_normal((4, 32, 24, 6))).astype("<c8")
    arrays = {"pred": k, "target": k[::-1].copy(), "mask": (r.random((32, 24, 6)) > 0.5)}
    arrays["mask"] = arrays["mask"].astype(np.uint8)
    opts = {"compression": "gzip", "compression_opts": 1, "attrs": {"rung": "R4"}}
    if chunked:
        arrays, opts = {"k": k}, {**opts, "chunks": {"k": (1, 32, 24, 6)}, "shuffle": True}
    every = min(os.cpu_count() or 1, native.GZIP_MAX_THREADS)
    seen = set()
    for t in (1, 2, 3, 8, every, None):
        p = tmp_path / f"t{t}.h5"
        native.write_h5(p, arrays, threads=t, **opts)
        seen.add(p.read_bytes())
    assert len(seen) == 1
