"""HDF5 probes (``core/hdf5_list.rs`` through ``readers/containers.py``) against h5py.

Listing order, kinds, shapes and dtypes, key tests, attributes and the ISMRMRD sniff are compared
with the python backend (h5py) on the same file; a probe keeps no handle open, so the file can be
rewritten in place after it.
"""

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

from spectramr.data.readers import containers, headers, native_only, reader_backend  # noqa: E402
from spectramr.data.readers.hdf5 import headers_hdf5  # noqa: E402


@pytest.fixture
def backend(monkeypatch):
    def use(name):
        monkeypatch.setattr(reader_backend, "READER_BACKEND", name)

    return use


def _both(backend, fn, *args):
    backend("native")
    got = fn(*args)
    backend("python")
    return got, fn(*args)


def _tree(path):
    with h5py.File(path, "w") as f:
        for n in ["b", "a-b", "A", "_z", "é"]:
            f.create_dataset(n, data=np.zeros((2, 3), "<f4"))
        f.create_group("a").create_dataset("z", data=np.int16(1))
        g = f.create_group("t", track_order=True)
        for n in ["z", "b", "y"]:
            g.create_dataset(n, data=np.arange(3))
        g.create_group("m")
        f["a"].attrs["note"] = "x"
    return path


def test_members_are_listed_in_h5py_order(tmp_path, backend) -> None:
    p = _tree(tmp_path / "f.h5")
    for group in ["/", "a", "/t", "t/"]:
        got, want = _both(backend, containers.list_members, p, group)
        assert got == want


DTYPES = ["<f4", ">f4", "<i2", ">i8", "u1", "<c8", ">c16", "?", "<f2"]


def test_dtypes_and_shapes_match_h5py(tmp_path, backend) -> None:
    p = tmp_path / "d.h5"
    with h5py.File(p, "w") as f:
        for i, dt in enumerate(DTYPES):
            f.create_dataset(f"n{i}", data=np.zeros((i + 1, 2), dt))
        f["vlen"] = "text"
        f["fixed"] = np.bytes_(b"abc")
        f.create_dataset(
            "enum", data=np.int8(1), dtype=h5py.enum_dtype({"a": 0, "b": 1}, basetype="i1")
        )
        f.create_dataset("compound", data=np.zeros(2, [("x", "<i4"), ("y", "<f8")]))
        f.create_dataset("empty", shape=(0, 4), dtype="<f8")
    got, want = _both(backend, containers.list_members, p)
    assert [(m.name, m.kind, m.shape) for m in got] == [(m.name, m.kind, m.shape) for m in want]
    for g, w in zip(got, want, strict=True):
        if g.name == "compound":
            assert g.dtype is None and w.dtype.names == ("x", "y")  # pinned difference
        else:
            assert g.dtype == w.dtype and g.dtype.str == w.dtype.str, g.name


def test_read_headers_lists_every_dataset_in_visititems_order(tmp_path) -> None:
    p = _tree(tmp_path / "f.h5")
    got = headers.hdf5_headers(p)
    want = headers_hdf5(p)
    assert [(h.key, h.shape, h.dtype) for h in got] == [(h.key, h.shape, h.dtype) for h in want]


KEYS = ["a", "/a", "a/", "a/z", "/a/z", "a//z", "a/q", "b/x", "t/m", "nope", "/", "", "é"]


def test_key_tests_match_h5py(tmp_path, backend) -> None:
    p = _tree(tmp_path / "f.h5")
    for key in KEYS:
        got, want = _both(backend, containers.has_member, p, key)
        assert got == want, key


def test_dangling_links_are_not_members(tmp_path, backend) -> None:
    p = _tree(tmp_path / "f.h5")
    with h5py.File(p, "a") as f:
        f["soft"] = h5py.SoftLink("/nowhere")
    got, want = _both(backend, containers.has_member, p, "soft")
    assert (got, want) == (False, True)  # pinned difference: h5py lists the link itself
    got, want = _both(backend, containers.list_members, p)
    assert [m.name for m in want if m.name != "soft"] == [m.name for m in got]


def _same(a, b):
    assert type(a) is type(b), (a, b)
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    elif isinstance(a, list):
        assert len(a) == len(b) and all(_same(x, y) is None for x, y in zip(a, b, strict=True))
    else:
        assert a == b or (a != a and b != b)


def test_attributes_match_h5py(tmp_path, backend) -> None:
    p = _tree(tmp_path / "f.h5")
    with h5py.File(p, "a") as f:
        f.attrs["acquisition"] = "CORPD_FBK"
        f.attrs["max"] = np.float64(0.25)
        f.attrs["shape"] = np.arange(3, dtype="<i4")
        f.attrs["raw"] = np.bytes_(b"\xff\x00x")
        f["b"].attrs["norm"] = np.float32(2.5)
        f["b"].attrs["flag"] = np.bool_(True)
        f["t"].attrs["c"] = np.complex64(1 + 2j)
    for name in ["/", "b", "/t", "a"]:
        got, want = _both(backend, containers.read_attrs, p, name)
        assert got.keys() == want.keys()
        for k in want:
            _same(got[k], want[k])


def test_a_probe_keeps_no_handle_and_sees_an_in_place_rewrite(tmp_path, backend) -> None:
    from spectramr.data.readers import read_headers, resolve_reader

    p = _tree(tmp_path / "f.h5")
    for name in ["native", "python"]:
        backend(name)
        open_before = native.hdf5_open_files()
        native_only._sniff.cache_clear()
        assert resolve_reader(p).name == "hdf5"
        read_headers(p)
        containers.list_members(p)
        containers.has_member(p, "a")
        containers.read_attrs(p)
        assert native.hdf5_open_files() == open_before
        with h5py.File(p, "w") as f:  # libhdf5 refuses to truncate a file it holds open
            f.create_dataset("kspace", data=np.zeros((4, 5), "<c8"))
        assert [m.name for m in containers.list_members(p)] == ["kspace"]
        assert [h.key for h in read_headers(p)] == ["kspace"]
        _tree(p)


def _ismrmrd(path, group="dataset", parts=("data", "xml")):
    with h5py.File(path, "w") as f:
        g = f.create_group(group) if group else f
        for part in parts:
            g.create_dataset(part, data=np.zeros(2))
    return path


SNIFF = {
    "fastmri.h5": lambda p: _tree(p),
    "ismrmrd.h5": lambda p: _ismrmrd(p),
    "renamed.h5": lambda p: _ismrmrd(p, group="scan0"),
    "root.h5": lambda p: _ismrmrd(p, group=None),
    "no_xml.h5": lambda p: _ismrmrd(p, parts=("data",)),
    "empty.h5": lambda p: p.write_bytes(b""),
    "not_hdf5.h5": lambda p: p.write_bytes(b"plain text, not an hdf5 file at all"),
    "empty_hdf5.h5": lambda p: h5py.File(p, "w").close(),
}


@pytest.mark.parametrize("name", sorted(SNIFF))
def test_the_ismrmrd_sniff_decides_as_the_h5py_walk(tmp_path, backend, name) -> None:
    p = tmp_path / name
    SNIFF[name](p)
    native_only._sniff.cache_clear()
    got, want = _both(
        backend, lambda: (native_only._sniff.cache_clear(), native_only.is_ismrmrd_container(p))[1]
    )
    assert got == want == (name in ("ismrmrd.h5", "renamed.h5", "root.h5"))


def test_string_datasets_return_h5py_bytes(tmp_path, backend) -> None:
    p = tmp_path / "s.h5"
    with h5py.File(p, "w") as f:
        f["utf8"] = "<ismrmrdHeader>µ</ismrmrdHeader>"
        f.create_dataset("raw", data=b"\xff\xfe<xml/>", dtype=h5py.string_dtype("ascii"))
        f["fixed"] = np.bytes_(b"head\x00\x00")
        f["fixed_mid"] = np.array(b"a\x00b", dtype="S6")
        for pad, name in [(h5py.h5t.STR_NULLTERM, "nullterm"), (h5py.h5t.STR_SPACEPAD, "spacepad")]:
            tid = h5py.h5t.C_S1.copy()
            tid.set_size(8)
            tid.set_strpad(pad)
            ds = h5py.h5d.create(f.id, name.encode(), tid, h5py.h5s.create(h5py.h5s.SCALAR))
            ds.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array(b"ab \x00c  ", dtype="S8"), mtype=tid)
    for key in ["utf8", "raw", "fixed", "fixed_mid", "nullterm", "spacepad"]:
        got, want = _both(backend, containers.read_string, p, key)
        assert type(got) is type(want) and got == want, key


def test_non_string_and_non_scalar_datasets_are_refused_by_name(tmp_path) -> None:
    p = tmp_path / "s.h5"
    with h5py.File(p, "w") as f:
        f["num"] = np.float32(1)
        f["many"] = np.array([b"a", b"b"], dtype=h5py.string_dtype())
    with pytest.raises(NotImplementedError, match="not a string dataset"):
        native.hdf5_string(str(p), "num")
    with pytest.raises(NotImplementedError, match="only a scalar string"):
        native.hdf5_string(str(p), "many")
    with pytest.raises(KeyError, match="no dataset"):
        native.hdf5_string(str(p), "absent")


def test_corrupt_files_raise_by_name(tmp_path) -> None:
    p = _tree(tmp_path / "f.h5")
    whole = p.read_bytes()
    p.write_bytes(whole[: len(whole) // 2])
    for call in (lambda: native.hdf5_members(str(p)), lambda: native.hdf5_contains(str(p), "a")):
        with pytest.raises(OSError, match="truncated"):
            call()
    q = tmp_path / "text.h5"
    q.write_bytes(b"\0" * 4096)
    with pytest.raises(OSError, match="not a readable HDF5 file"):
        native.hdf5_attrs(str(q))
    with pytest.raises(KeyError, match="no group"):
        native.hdf5_members(str(_tree(tmp_path / "g.h5")), "absent")
