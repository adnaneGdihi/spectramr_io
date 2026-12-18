"""Gap 6: ``hdf5_info`` and ``hdf5_links`` against h5py's own view of chunks, filters and links."""

import h5py
import numpy as np
import pytest
from spectramr_io import _native

native = pytest.importorskip("spectramr_io", reason="build it first")


def test_chunks_and_filters_match_h5py(tmp_path):
    p = tmp_path / "f.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("a", data=np.zeros((8, 6), "<f4"), chunks=(4, 3), compression="gzip",
                         compression_opts=3, shuffle=True, fletcher32=True)
        f.create_dataset("c", data=np.zeros(5))
        f.create_dataset("m", shape=(0, 4), maxshape=(None, 4), chunks=(2, 4))
    a = _native.hdf5_info(str(p), "a")
    with h5py.File(p) as f:
        d = f["a"]
        assert a["chunks"] == d.chunks and a["compression"] == d.compression
        assert a["compression_opts"] == d.compression_opts and a["shuffle"] and a["fletcher32"]
        assert a["maxshape"] == d.maxshape
    c = _native.hdf5_info(str(p), "c")
    assert c["layout"] == "contiguous" and c["chunks"] is None and c["filters"] == []
    assert _native.hdf5_info(str(p), "m")["maxshape"] == (None, 4)
    assert _native.hdf5_info(str(p), "/")["kind"] == "group"


def test_soft_hard_and_external_links(tmp_path):
    p = tmp_path / "l.h5"
    with h5py.File(tmp_path / "ext.h5", "w") as f:
        f["x"] = np.arange(2)
    with h5py.File(p, "w") as f:
        f["d"] = np.arange(3)
        f["hard"] = f["d"]
        f["soft"] = h5py.SoftLink("/d")
        f["ext"] = h5py.ExternalLink("ext.h5", "/x")
    by = {r["name"]: r for r in _native.hdf5_links(str(p), "/")}
    assert by["soft"]["kind"] == "soft" and by["soft"]["target"] == "/d"
    assert by["ext"]["kind"] == "external" and by["ext"]["file"] == "ext.h5"
    assert by["ext"]["target"] == "/x"
    assert by["hard"]["kind"] == "hard" and by["hard"]["address"] == by["d"]["address"]


def test_planted_missing_object_raises(tmp_path):
    with h5py.File(tmp_path / "m.h5", "w") as f:
        f["a"] = 1
    with pytest.raises(KeyError):
        _native.hdf5_info(str(tmp_path / "m.h5"), "nope")


def test_links_of_a_dense_group_are_listed(tmp_path):
    p = tmp_path / "d.h5"
    with h5py.File(p, "w", libver="latest") as f:
        g = f.create_group("g")
        for i in range(20):
            g[f"d{i}"] = i
        g["s"] = h5py.SoftLink("/g/d0")
    by = {r["name"]: r for r in _native.hdf5_links(str(p), "g")}
    assert len(by) == 21 and by["s"]["kind"] == "soft" and by["d3"]["kind"] == "hard"


def test_info_of_a_dataset_path_is_not_masked_by_group_lookup(tmp_path):
    p = tmp_path / "x.h5"
    with h5py.File(p, "w") as f:
        f["a/b"] = np.zeros(2)
    assert _native.hdf5_info(str(p), "a/b")["kind"] == "dataset"
    assert _native.hdf5_info(str(p), "a")["kind"] == "group"
