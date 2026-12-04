"""Deflated `.npz` members streamed into the caller's buffer, against `np.load`.

Selections include reversed and negative-step slices (runs out of order, so the decoder restarts),
a Fortran member, and corrupt archives that must raise before or while streaming, never panic.
"""

import io
import struct
import zipfile

import numpy as np
import pytest
from test_npy_png_robustness import _raises

native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")


def _member(arr, fortran=False):
    buf = io.BytesIO()
    a = np.asfortranarray(arr) if fortran else np.ascontiguousarray(arr)
    np.lib.format.write_array(buf, a, allow_pickle=False)
    return buf.getvalue()


def _npz(path, members, method=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(path, "w", compression=method) as z:
        for key, payload in members.items():
            z.writestr(key + ".npy", payload)
    return path


def _patch_central_size(path, new_size):
    """Rewrite the uncompressed size of the single member in the central directory (no ZIP64)."""
    raw = bytearray(path.read_bytes())
    at = raw.index(b"PK\x01\x02")
    raw[at + 24 : at + 28] = struct.pack("<I", new_size)
    path.write_bytes(bytes(raw))


@pytest.fixture
def volume():
    r = np.random.default_rng(3)
    return (r.standard_normal((6, 40, 56)) * 100).astype(np.float32)


@pytest.mark.parametrize(
    "sel",
    [
        None,
        (slice(2, 4),),
        (slice(None, None, -1),),
        (slice(None), slice(None, None, -2)),
        (Ellipsis, 3),
        (slice(None), slice(None), slice(None, None, -3)),
        (5, slice(10, 30)),
    ],
)
def test_deflated_selection_matches_np_load(tmp_path, volume, sel):
    path = _npz(tmp_path / "v.npz", {"vol": _member(volume)})
    want = np.load(path)["vol"]
    want = want if sel is None else want[sel]
    arr, _ = native.read_npy(str(path), key="vol", selector=sel)
    assert arr.dtype == want.dtype
    assert np.array_equal(np.asarray(arr), want)


def test_fortran_deflated_member_matches_np_load(tmp_path, volume):
    path = _npz(tmp_path / "f.npz", {"vol": _member(volume, fortran=True)})
    want = np.load(path)["vol"]
    assert np.isfortran(want)
    arr, _ = native.read_npy(str(path), key="vol", selector=(slice(None), slice(None, None, -1)))
    assert np.array_equal(np.asarray(arr), want[:, ::-1, :])


def test_complex_deflated_member_matches_np_load(tmp_path):
    z = (np.arange(24) + 1j * np.arange(24)[::-1]).reshape(2, 3, 4).astype(np.complex128)
    path = _npz(tmp_path / "c.npz", {"z": _member(z)})
    arr, _ = native.read_npy(str(path), key="z")
    assert arr.dtype == np.complex128
    assert np.array_equal(np.asarray(arr), np.load(path)["z"])


def test_only_member_without_key(tmp_path, volume):
    path = _npz(tmp_path / "one.npz", {"vol": _member(volume)})
    arr, _ = native.read_npy(str(path))
    assert np.array_equal(np.asarray(arr), volume)


def test_declared_size_beyond_the_stream_is_refused(tmp_path, volume):
    """A whole-array read reaches the tail and verifies it; a partial read does not (module doc)."""
    path = _npz(tmp_path / "long.npz", {"vol": _member(volume)})
    size = len(_member(volume))
    _patch_central_size(path, size + 16)
    with pytest.raises(ValueError, match="ends before"):
        native.read_npy(str(path), key="vol")


def test_declared_size_short_of_the_array_is_refused(tmp_path, volume):
    path = _npz(tmp_path / "short.npz", {"vol": _member(volume)})
    _patch_central_size(path, 200)
    with pytest.raises(ValueError, match="truncated"):
        native.read_npy(str(path), key="vol")


def test_size_bomb_is_refused_before_any_decoding(tmp_path, volume):
    path = _npz(tmp_path / "bomb.npz", {"vol": _member(volume)})
    _patch_central_size(path, 0xFFFF_FFF0)
    _raises(f"n.read_npy({str(path)!r}, key='vol')", "ValueError", "declares")


def test_stored_member_still_reads_in_place(tmp_path, volume):
    path = _npz(tmp_path / "s.npz", {"vol": _member(volume)}, method=zipfile.ZIP_STORED)
    arr, _ = native.read_npy(str(path), key="vol", selector=(slice(1, 3),))
    assert np.array_equal(np.asarray(arr), np.load(path)["vol"][1:3])
