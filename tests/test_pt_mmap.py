"""``map_pt`` / ``map_pt_dict`` against ``torch.load(mmap=True)``: the same values, dtypes, shapes and
element strides as zero-copy read-only views of the file, and a raised refusal (never a copy) when the
file cannot be mapped. float16 and bfloat16 are raw uint16 words, as in ``read_pt``.
"""

import gc
import zipfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")

DTYPES = [
    torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int8, torch.uint8, torch.int16,
    torch.int32, torch.int64, torch.bool, torch.complex64, torch.complex128, torch.uint16,
    torch.uint32, torch.uint64,
]


def _bits(a):
    return np.ascontiguousarray(a).view(np.uint8).tobytes()


def _tensor(dt):
    g = torch.Generator().manual_seed(7)
    x = torch.randint(0, 100, (4, 6, 5), generator=g).to(torch.float64)
    return x.to(torch.complex128).to(dt) if dt.is_complex else x.to(dt)


def _rss_mib():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096 / 2**20


@pytest.mark.parametrize("dt", DTYPES, ids=str)
@pytest.mark.parametrize("view", ["whole", "transpose", "stepped", "offset"])
def test_map_pt_is_torch_mmap(tmp_path, dt, view):
    base = _tensor(dt)
    t = {
        "whole": base,
        "transpose": base.transpose(0, 2),
        "stepped": base[:, ::2, 1:],
        "offset": base[2:],
    }[view]
    path = tmp_path / "t.pt"
    torch.save(t, path)
    want = torch.load(path, weights_only=True, mmap=True)
    got, attrs = native.map_pt(path)
    assert got.shape == tuple(want.shape)
    assert tuple(s // got.itemsize for s in got.strides) == want.stride()
    raw = dt in (torch.float16, torch.bfloat16)
    assert got.dtype == (np.dtype(np.uint16) if raw else want.numpy().dtype)
    assert attrs["torch_dtype"] == str(dt).removeprefix("torch.")
    w = want.view(torch.uint16) if raw else want
    assert _bits(got) == _bits(w.numpy())
    assert not got.flags.writeable
    first = (0,) * got.ndim
    with pytest.raises(ValueError):
        got[first] = got[first]
    assert type(got.base).__name__ == "PtMapping"


def test_map_pt_dict_is_the_payload_and_keeps_the_file_mapped(tmp_path):
    payload = {
        "maps": _tensor(torch.complex64),
        "meta": {"recipe": "r", "n": 3, "acs": [1, 2]},
        "extra": {"w": _tensor(torch.float32)},
    }
    torch.save(payload, tmp_path / "m.pt")
    want = torch.load(tmp_path / "m.pt", weights_only=True, mmap=True)
    got = native.map_pt_dict(tmp_path / "m.pt")
    assert list(got) == list(want)
    assert got["meta"] == want["meta"]
    only = native.map_pt_dict(tmp_path / "m.pt", keys=["maps"])
    assert list(only) == ["maps"]
    del want
    gc.collect()
    np.testing.assert_array_equal(got["maps"], payload["maps"].numpy())
    np.testing.assert_array_equal(got["extra"]["w"], payload["extra"]["w"].numpy())
    assert got["maps"].base is got["extra"]["w"].base  # one mapping for the file


def test_mapping_reads_no_pages_until_touched(tmp_path):
    n = 64 << 20  # complex64 elements: a 512 MiB payload
    torch.save({"maps": torch.zeros(n, dtype=torch.complex64)}, tmp_path / "big.pt")
    gc.collect()
    before = _rss_mib()
    got = native.map_pt_dict(tmp_path / "big.pt")["maps"]
    head = float(np.abs(got[:4]).sum())
    assert head == 0.0
    assert _rss_mib() - before < 64, "the file was read, not mapped"
    assert got.nbytes == n * 8


def test_compressed_member_raises_and_read_pt_still_reads_it(tmp_path):
    src = tmp_path / "s.pt"
    torch.save(_tensor(torch.float32), src)
    dst = tmp_path / "c.pt"
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for m in zin.infolist():
            zout.writestr(m.filename, zin.read(m))
    with pytest.raises(NotImplementedError, match="compressed"):
        native.map_pt(dst)
    with pytest.raises(NotImplementedError, match="compressed"):
        native.map_pt_dict(dst)
    np.testing.assert_array_equal(native.read_pt(dst)[0], _tensor(torch.float32).numpy())


def test_unaligned_storage_raises_never_copies(tmp_path):
    src = tmp_path / "s.pt"
    t = _tensor(torch.float64)
    torch.save(t, src)
    refused = mapped = 0
    for k in range(8):
        dst = tmp_path / f"u{k}.pt"
        with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
            zout.writestr("pad/" + "x" * k, b"")
            for m in zin.infolist():
                zout.writestr(m.filename, zin.read(m))
        try:
            got, _ = native.map_pt(dst)
        except NotImplementedError as e:
            assert "aligned" in str(e)
            refused += 1
        else:
            np.testing.assert_array_equal(got, t.numpy())
            assert got.ctypes.data % 8 == 0
            mapped += 1
    assert refused and mapped


def test_legacy_file_and_bad_key_raise(tmp_path):
    torch.save(_tensor(torch.float32), tmp_path / "old.pt", _use_new_zipfile_serialization=False)
    with pytest.raises(NotImplementedError, match="legacy"):
        native.map_pt(tmp_path / "old.pt")
    torch.save({"a": _tensor(torch.float32)}, tmp_path / "d.pt")
    with pytest.raises(KeyError, match="nope"):
        native.map_pt(tmp_path / "d.pt", key="nope")
    with pytest.raises((OSError, ValueError)):
        native.map_pt(tmp_path / "absent.pt")
