"""``npz_members`` (``core/npz_list.rs``) through ``containers.list_members`` against numpy.

Names in archive order as ``NpzFile.files``, and per ``.npy`` member the shape and dtype numpy
loads; only the central directory and each member's header are read.
"""

import zipfile

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

from spectramr.data.readers import containers, reader_backend  # noqa: E402


@pytest.fixture(autouse=True)
def _native(monkeypatch):
    monkeypatch.setattr(reader_backend, "READER_BACKEND", "native")


ARRAYS = {
    "z": np.zeros((3, 4), "<f4"),
    "a": np.arange(5, dtype=">i8"),
    "c": np.ones((2, 2), "<c8"),
    "f": np.asfortranarray(np.ones((2, 3), "<f8")),
    "s": np.float16(1.5),
    "empty": np.zeros((0, 7), "u1"),
    "obj": np.array([{"k": 1}, None], dtype=object),
}


@pytest.mark.parametrize("compressed", [False, True])
def test_members_shapes_and_dtypes_equal_numpy(tmp_path, compressed) -> None:
    p = tmp_path / "a.npz"
    (np.savez_compressed if compressed else np.savez)(p, **ARRAYS)
    got = containers.list_members(p)
    with np.load(p, allow_pickle=True) as z:
        assert [m.name for m in got] == z.files
        for m in got:
            assert m.shape == z[m.name].shape and m.dtype == z[m.name].dtype, m.name
            assert m.dtype.str == z[m.name].dtype.str, m.name
    assert containers.has_member(p, "obj") and containers.has_member(p, "obj.npy")
    assert not containers.has_member(p, "missing")


def test_a_member_without_an_npy_header_is_listed_without_shape(tmp_path) -> None:
    p = tmp_path / "a.npz"
    np.savez(p, x=np.zeros(3))
    with zipfile.ZipFile(p, "a") as z:
        z.writestr("notes.txt", "free text")
        z.writestr("rec.npy", _structured_npy())
    got = containers.list_members(p)
    with np.load(p) as z:
        assert [m.name for m in got] == z.files
    assert [(m.shape, m.dtype) for m in got[1:]] == [(None, None), (None, None)]


def _structured_npy():
    import io

    b = io.BytesIO()
    np.save(b, np.zeros(2, [("x", "<i4")]))
    return b.getvalue()


def test_a_deflated_listing_inflates_only_the_headers(tmp_path) -> None:
    """The deflate data is corrupted past each header: listing works, loading does not."""
    p = tmp_path / "a.npz"
    np.savez_compressed(p, big=np.random.default_rng(0).random((256, 256)))
    raw = bytearray(p.read_bytes())
    raw[2000:2064] = bytes(64)
    p.write_bytes(bytes(raw))
    (m,) = containers.list_members(p)
    assert (m.name, m.shape, m.dtype) == ("big", (256, 256), np.dtype("<f8"))
    with pytest.raises(ValueError):
        native.read_npy(str(p), "big")


@pytest.mark.parametrize(
    ("cut", "match"),
    [(10, "end of central directory|not a zip|directory"), (-30, "directory|signature")],
)
def test_corrupt_archives_raise_by_name(tmp_path, cut, match) -> None:
    p = tmp_path / "a.npz"
    np.savez(p, x=np.zeros(3))
    raw = p.read_bytes()
    p.write_bytes(raw[:cut] if cut > 0 else raw[:cut] + bytes(30))
    with pytest.raises((ValueError, OSError), match=match):
        native.npz_members(str(p))


def test_an_oversized_header_is_refused(tmp_path) -> None:
    p = tmp_path / "a.npz"
    head = b"\x93NUMPY\x02\x00" + (2_000_000).to_bytes(4, "little")
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("x.npy", head + b" " * 2_000_000)
    with pytest.raises(ValueError, match="listing limit"):
        native.npz_members(str(p))


def test_the_python_backend_names_npz_native_only(tmp_path, monkeypatch) -> None:
    p = tmp_path / "a.npz"
    np.savez(p, x=np.zeros(3))
    monkeypatch.setattr(reader_backend, "READER_BACKEND", "python")
    with pytest.raises(NotImplementedError, match="native-only"):
        containers.list_members(p)
