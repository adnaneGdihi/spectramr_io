"""Native ``read_pt_dict`` and ``read_pt_meta`` against ``torch.load(weights_only=True)``.

Every file is written by ``torch.save`` in the test, so the oracle is torch's own read of the same
bytes: the dict read must equal it bitwise, value for value and type for type (half floats are the
reader's raw 16-bit words). The real M4Raw coil-map store is read as well when it is on disk.
"""

import collections
import glob
import zipfile

import numpy as np
import pytest
from _pt_oracle import DTYPES, base, coil_store, same

torch = pytest.importorskip("torch")
native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

REAL = sorted(
    glob.glob("/project/johnsson/agdihi/gan_mri/databases/m4raw/coil_maps/**/*.pt", recursive=True)
)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
def test_every_dtype_in_a_dict_with_meta_equals_torch_load(tmp_path, dtype):
    payload = {"x": base(dtype), "meta": {"name": "n", "k": 3, "f": 0.25, "l": [1, 2.5, "s"]}}
    torch.save(payload, tmp_path / "a.pt")
    same(native.read_pt_dict(tmp_path / "a.pt"), torch.load(tmp_path / "a.pt", weights_only=True))


@pytest.mark.parametrize("shape", [(), (0,), (0, 3), (3, 0), (1,), (2, 0, 4)], ids=str)
def test_zero_dim_and_empty_tensors(tmp_path, shape):
    payload = {"x": torch.zeros(shape, dtype=torch.complex64), "y": torch.ones(shape)}
    torch.save(payload, tmp_path / "a.pt")
    same(native.read_pt_dict(tmp_path / "a.pt"), torch.load(tmp_path / "a.pt", weights_only=True))


def test_the_m4raw_coil_map_store_shape(tmp_path):
    store = coil_store()
    torch.save(store, tmp_path / "m.pt")
    got = native.read_pt_dict(tmp_path / "m.pt")
    same(got, torch.load(tmp_path / "m.pt", weights_only=True))
    assert got["meta"]["shape"] == [18, 4, 256, 256]


@pytest.mark.skipif(not REAL, reason="no M4Raw coil-map store on this machine")
@pytest.mark.parametrize("i", [0, 97, 200, 390])
def test_real_m4raw_coil_maps_equal_torch_load(i):
    p = REAL[min(i, len(REAL) - 1)]
    same(native.read_pt_dict(p), torch.load(p, weights_only=True, mmap=True))


def test_hardware_warp_artifact_shape(tmp_path):
    g = torch.Generator().manual_seed(1)
    art = {"points": torch.randn(37, 3, generator=g), "residual": torch.randn(37, generator=g)}
    torch.save(art, tmp_path / "w.pt")
    same(native.read_pt_dict(tmp_path / "w.pt"), art)


def test_nested_containers_int_keys_tuples_and_ordered_dict(tmp_path):
    payload = {
        "od": collections.OrderedDict(a=torch.arange(3), b=None),
        1: "int key",
        "t": (1, "a", (2.5, torch.ones(2))),
        "l": [[], {}, ()],
        "flags": [True, False, None],
        "big": [2**40, -(2**40), -1, 65536, 255, 256],
        "float": [float("inf"), float("-inf"), -0.0, 1e-300],
        "text": "unicodé ✓",
    }
    torch.save(payload, tmp_path / "n.pt")
    got = native.read_pt_dict(tmp_path / "n.pt")
    want = torch.load(tmp_path / "n.pt", weights_only=True)
    assert type(want["od"]) is collections.OrderedDict and type(got["od"]) is dict
    want["od"] = dict(want["od"])
    same(got, want)


def test_nan_keeps_its_bits(tmp_path):
    torch.save({"f": [float("nan")]}, tmp_path / "n.pt")
    assert np.isnan(native.read_pt_dict(tmp_path / "n.pt")["f"][0])


def test_keys_select_top_level_entries_in_order_and_skip_the_rest(tmp_path):
    torch.save(coil_store(), tmp_path / "m.pt")
    got = native.read_pt_dict(tmp_path / "m.pt", keys=["extra", "meta"])
    assert list(got) == ["extra", "meta"]
    same(got, {k: torch.load(tmp_path / "m.pt", weights_only=True)[k] for k in ("extra", "meta")})
    assert native.read_pt_dict(tmp_path / "m.pt", keys=[]) == {}
    with pytest.raises(KeyError, match="nope"):
        native.read_pt_dict(tmp_path / "m.pt", keys=["maps", "nope"])
    with pytest.raises(TypeError):
        native.read_pt_dict(tmp_path / "m.pt", keys="maps")


def test_a_bare_tensor_root_is_returned_as_an_array(tmp_path):
    torch.save(torch.arange(6.0).reshape(2, 3), tmp_path / "t.pt")
    same(native.read_pt_dict(tmp_path / "t.pt"), torch.arange(6.0).reshape(2, 3))
    with pytest.raises(ValueError, match="not a dict"):
        native.read_pt_dict(tmp_path / "t.pt", keys=["a"])


def test_views_and_shared_storage_are_read_as_their_own_arrays(tmp_path):
    t = torch.arange(24.0).reshape(4, 6)
    payload = {"v": t[:, ::2], "tr": t.T, "a": t, "b": t}
    torch.save(payload, tmp_path / "v.pt")
    same(native.read_pt_dict(tmp_path / "v.pt"), torch.load(tmp_path / "v.pt", weights_only=True))


def test_meta_reads_one_entry_without_opening_any_storage(tmp_path):
    torch.save(coil_store(), tmp_path / "m.pt")
    # Every storage member is replaced by one byte: a meta read must not notice.
    with (
        zipfile.ZipFile(tmp_path / "m.pt") as zin,
        zipfile.ZipFile(tmp_path / "broken.pt", "w") as zout,
    ):
        for info in zin.infolist():
            data = zin.read(info.filename)
            zout.writestr(info.filename, b"x" if "/data/" in info.filename else data)
    meta = native.read_pt_meta(tmp_path / "broken.pt", "meta")
    same(meta, torch.load(tmp_path / "m.pt", weights_only=True)["meta"])
    with pytest.raises(ValueError, match=r"broken\.pt.*declared size"):
        native.read_pt_dict(tmp_path / "broken.pt")


def test_meta_refuses_a_tensor_a_missing_key_and_a_non_dict_root(tmp_path):
    torch.save({"maps": torch.ones(2), "nest": {"t": torch.ones(1)}, "k": 1}, tmp_path / "m.pt")
    assert native.read_pt_meta(tmp_path / "m.pt", "k") == 1
    for key in ("maps", "nest"):
        with pytest.raises(ValueError, match="holds a tensor"):
            native.read_pt_meta(tmp_path / "m.pt", key)
    with pytest.raises(KeyError, match="nope"):
        native.read_pt_meta(tmp_path / "m.pt", "nope")
    torch.save(torch.ones(2), tmp_path / "t.pt")
    with pytest.raises(ValueError, match="not a dict"):
        native.read_pt_meta(tmp_path / "t.pt", "k")


def test_a_big_store_reads_bitwise(tmp_path):
    store = {"maps": base(torch.complex64, (16, 256, 256)), "meta": {"n": 16}}
    torch.save(store, tmp_path / "b.pt")
    same(native.read_pt_dict(tmp_path / "b.pt"), store)
