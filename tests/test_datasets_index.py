"""`DatasetIndex`: canonical bytes, digest and pickling; refusals of corrupt bytes and unknown
families; a slice item reads its slice only (read-syscall bytes from /proc/self/io)."""

from __future__ import annotations

import pickle

import h5py
import numpy as np
import pytest
import torch

native = pytest.importorskip("spectramr_io")
plane = pytest.importorskip("spectramr.data.plane", exc_type=ImportError)

FAMILY = "universal_fastmri_h5"
OPTIONS = [
    ("head.CoilCombineTransform.method", "none"),
    ("head.CoilCombineTransform.pairing", "slice_interleave"),
    ("precision", "single"),
    ("compute", None),
]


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
    idx = native.DatasetIndex(FAMILY, _entries(volume[0]), OPTIONS)
    back = native.DatasetIndex.from_bytes(idx.to_bytes())
    assert back.to_bytes() == idx.to_bytes() and back.digest() == idx.digest()
    assert pickle.loads(pickle.dumps(idx)).digest() == idx.digest()
    assert len(idx.digest()) == 64 and len(idx) == 3
    moved = native.DatasetIndex(FAMILY, _entries(volume[0])[::-1], OPTIONS)
    assert moved.digest() != idx.digest()


def test_corrupt_bytes_and_unknown_values_raise(volume):
    raw = native.DatasetIndex(FAMILY, _entries(volume[0]), OPTIONS).to_bytes()
    for cut in (raw[:5], raw[:-1], raw + b"\0"):
        with pytest.raises(ValueError, match=r"corrupt|magic"):
            native.DatasetIndex.from_bytes(cut)
    with pytest.raises(ValueError, match="unknown dataset family"):
        native.DatasetIndex("nope", [], [])
    with pytest.raises(TypeError):
        native.DatasetIndex(FAMILY, [(str(volume[0]), 0, "g", [], [("x", 1j)])], OPTIONS)
    with pytest.raises(IndexError):
        _get(native.DatasetIndex(FAMILY, _entries(volume[0]), OPTIONS), 3)
    with pytest.raises(ValueError, match="got 7 elements"):
        native.DatasetIndex(FAMILY, [(str(volume[0]), 0, "g", [], [], [], [])], OPTIONS)


def _get(idx, i):
    from spectramr.data.volumes.encodings import read_nifti

    return idx.get(i, plane.ScalarImage, plane.Subject, read_nifti)


def _rchar() -> int:
    with open("/proc/self/io") as f:
        return int(next(line for line in f if line.startswith("rchar")).split()[1])


def test_a_slice_item_reads_its_slice_only(volume):
    path, k = volume
    idx = native.DatasetIndex(FAMILY, [(str(path), 17, "g", [], [])], OPTIONS)
    whole = native.DatasetIndex(FAMILY, [(str(path), None, "g", [], [])], OPTIONS)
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


def test_a_declared_shape_past_the_file_raises_before_allocating(tmp_path):
    path = tmp_path / "big.h5"
    with h5py.File(path, "w") as f:  # libver earliest: v1 headers, no checksum over the dims
        f["kspace"] = np.zeros((1, 1, 2, 7919), np.complex64)
    raw = path.read_bytes()
    dim = (7919).to_bytes(8, "little")
    assert dim in raw
    path.write_bytes(raw.replace(dim, (7919 << 24).to_bytes(8, "little")))
    idx = native.DatasetIndex(FAMILY, [(str(path), None, "g", [], [])], OPTIONS)
    with pytest.raises(OSError, match="cannot hold"):
        _get(idx, 0)


M4RAW_OPTIONS = [
    ("use_repetitions", True),
    ("target_mode", "complex_mean"),
    ("nex_target_exclude_input", False),
    ("nex_fallback", "error"),
    ("coil_processing_mode", "none"),
    ("emit_alternate_input", False),
    ("emit_heldout_repetitions", False),
    ("emit_target_alt", False),
    ("repetition_stack", False),
    ("precision", "single"),
    ("compute", None),
    ("group", "repetitions"),
]


@pytest.mark.parametrize("family, options", [(FAMILY, OPTIONS), ("m4raw_group", M4RAW_OPTIONS)])
def test_each_family_refuses_an_unknown_a_missing_and_a_repeated_option(family, options):
    native.DatasetIndex(family, [], options)
    with pytest.raises(ValueError, match='no option "bogus"'):
        native.DatasetIndex(family, [], [*options, ("bogus", 1)])
    with pytest.raises(ValueError, match="precision is required"):
        native.DatasetIndex(family, [], [o for o in options if o[0] != "precision"])
    with pytest.raises(ValueError, match="given twice"):
        native.DatasetIndex(family, [], [*options, options[0]])


def test_a_random_input_under_complex_mean_is_refused_at_construction():
    random = [*M4RAW_OPTIONS, ("input_repetition", "random"), ("pair_seed", None)]
    assert ("target_mode", "complex_mean") in random
    with pytest.raises(ValueError, match="not read under target_mode='complex_mean'"):
        native.DatasetIndex("m4raw_group", [], random)


def test_stamped_arrays_have_c_strides_even_when_empty(volume):
    shapes = [(0,), (0, 3), (2, 0, 3), (2, 3)]
    meta = [(f"a{i}", np.zeros(s, dtype=np.float32)) for i, s in enumerate(shapes)]
    idx = native.DatasetIndex(FAMILY, [(str(volume[0]), 0, "g", [], meta)], OPTIONS)
    item = _get(idx, 0)
    for i, s in enumerate(shapes):
        t = item[f"a{i}"]
        assert tuple(t.shape) == s and t.stride() == torch.empty(s).stride(), (s, t.stride())
        assert t.numpy().flags.writeable
