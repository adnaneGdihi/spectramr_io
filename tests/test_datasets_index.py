"""`DatasetIndex`: canonical bytes, digest and pickling; refusals of corrupt bytes and unknown
families; a slice item reads its slice only (read-syscall bytes from /proc/self/io)."""

from __future__ import annotations

import pickle

import h5py
import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")
plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)

FAMILY = "universal_fastmri_h5"


def _entries(path, n=3):
    meta = [("file_id", "f"), ("has_target", True), ("contrast_idx", 2)]
    meta.append(("physics", np.arange(6, dtype=np.float32)))
    return [(str(path), s, "g", [], meta) for s in range(n)]


@pytest.fixture
def volume(tmp_path):
    path = tmp_path / "v.h5"
    g = np.random.default_rng(0)
    k = (g.standard_normal((64, 4, 32, 32)) + 1j * g.standard_normal((64, 4, 32, 32))).astype(
        np.complex64
    )
    with h5py.File(path, "w") as f:
        f["kspace"] = k  # contiguous: a slice read is one pread of its bytes
    return path, k


def test_bytes_round_trip_and_digest(volume):
    idx = native.DatasetIndex(FAMILY, _entries(volume[0]), [("coil_processing_mode", "none")])
    back = native.DatasetIndex.from_bytes(idx.to_bytes())
    assert back.to_bytes() == idx.to_bytes() and back.digest() == idx.digest()
    assert pickle.loads(pickle.dumps(idx)).digest() == idx.digest()
    assert len(idx.digest()) == 64 and len(idx) == 3
    moved = native.DatasetIndex(FAMILY, _entries(volume[0])[::-1], [])
    assert moved.digest() != idx.digest()


def test_corrupt_bytes_and_unknown_values_raise(volume):
    raw = native.DatasetIndex(FAMILY, _entries(volume[0]), []).to_bytes()
    for cut in (raw[:5], raw[:-1], raw + b"\0"):
        with pytest.raises(ValueError, match=r"corrupt|magic"):
            native.DatasetIndex.from_bytes(cut)
    with pytest.raises(ValueError, match="unknown dataset family"):
        native.DatasetIndex("nope", [], [])
    with pytest.raises(TypeError):
        native.DatasetIndex(FAMILY, [(str(volume[0]), 0, "g", [], [("x", 1.5)])], [])
    with pytest.raises(IndexError):
        _get(native.DatasetIndex(FAMILY, _entries(volume[0]), []), 3)


def _get(idx, i):
    from spectramr.data.volumes.encodings import read_nifti

    return idx.get(i, plane.ScalarImage, plane.Subject, read_nifti)


def _rchar() -> int:
    with open("/proc/self/io") as f:
        return int(next(line for line in f if line.startswith("rchar")).split()[1])


def test_a_slice_item_reads_its_slice_only(volume):
    path, k = volume
    idx = native.DatasetIndex(FAMILY, [(str(path), 17, "g", [], [])], [], derive=False)
    whole = native.DatasetIndex(FAMILY, [(str(path), None, "g", [], [])], [], derive=False)
    _get(idx, 0)
    _get(whole, 0)  # warm the handle cache, so only sample reads are counted below
    before = _rchar()
    item = _get(idx, 0)
    sliced = _rchar() - before
    before = _rchar()
    _get(whole, 0)
    full = _rchar() - before
    assert sliced <= 2 * k[17].nbytes < k.nbytes <= full
    assert np.array_equal(item["kspace"].data.numpy(), k[17][..., None])
    assert item["input"] is item["kspace"] and item["target"] is not item["kspace"]
