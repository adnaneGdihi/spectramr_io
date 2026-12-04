"""Native ``.pt`` tensor reader against ``torch.load(weights_only=True)``: bit-exact values.

Every file is written by ``torch.save`` in the test, so the oracle is torch's own read of the same
bytes. Float16 and bfloat16 come back as raw 16-bit words (the oracle is viewed as uint16 too);
``attrs["torch_dtype"]`` names the float. Selections are checked against NumPy indexing of the
oracle, which is what the reader implements. Deflated members and big-endian storage are built by
rewriting a torch file, since ``torch.save`` never writes them.
"""

import zipfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
native = pytest.importorskip("spectramr_native", reason="build it first: make -C native develop")

DTYPES = [
    torch.float32,
    torch.float64,
    torch.float16,
    torch.bfloat16,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.bool,
    torch.complex64,
    torch.complex128,
    torch.uint16,
    torch.uint32,
    torch.uint64,
]
SELECTIONS = [
    None,
    (),
    1,
    -1,
    (Ellipsis, 2),
    (slice(None, None, -1), 0),
    (slice(1, 3), Ellipsis),
    (slice(None), slice(None, None, 2)),
    (slice(None, None, -1), Ellipsis),
    (1, slice(1, 3), Ellipsis),
    (slice(None), 2, slice(None)),
    (Ellipsis, slice(1, 4)),
]


def _base(dtype, shape=(3, 4, 5)):
    g = torch.Generator().manual_seed(0)
    if dtype.is_complex:
        return torch.randn(shape, generator=g, dtype=torch.float32).to(dtype) * (1 + 1j)
    if dtype == torch.bool:
        return torch.rand(shape, generator=g) > 0.5
    if dtype.is_floating_point:
        return (torch.randn(shape, generator=g) * 100).to(dtype)
    return (
        torch.randint(-100, 100, shape, generator=g).to(dtype)
        if dtype.is_signed
        else (torch.randint(0, 200, shape, generator=g).to(dtype))
    )


def _numpy(t: torch.Tensor) -> np.ndarray:
    """The oracle as NumPy, with 16-bit floats as their raw words (what the reader returns)."""
    t = t.detach()
    if t.dtype in (torch.float16, torch.bfloat16):
        t = t.view(torch.uint16)
    return t.numpy()


def _get(obj, path: str):
    for seg in path.split("/") if path else []:
        obj = obj[int(seg)] if isinstance(obj, (list, tuple)) else obj[seg]
    return obj


def _assert_same(got: np.ndarray, want: np.ndarray) -> None:
    want = np.asarray(want)
    assert got.dtype == want.dtype, (got.dtype, want.dtype)
    assert got.shape == want.shape
    assert got.tobytes() == np.ascontiguousarray(want).tobytes()


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("sel", SELECTIONS, ids=str)
def test_dtype_and_selection_match_torch(tmp_path, dtype, sel):
    t = _base(dtype)
    path = tmp_path / "t.pt"
    torch.save(t, path)
    got, attrs = native.read_pt(str(path), None, sel)
    oracle = _numpy(torch.load(path, weights_only=True))
    _assert_same(got, oracle[sel] if sel is not None else oracle)
    assert attrs["torch_dtype"] == str(dtype).split(".")[-1]
    assert attrs["raw_bits"] == (dtype in (torch.float16, torch.bfloat16))
    assert attrs["source_format"] == "torch_pt"


@pytest.mark.parametrize("shape", [(), (0, 3), (7,), (2, 0, 4)], ids=str)
def test_zero_dim_and_empty_shapes(tmp_path, shape):
    t = _base(torch.float32, shape)
    torch.save(t, tmp_path / "e.pt")
    got, _ = native.read_pt(str(tmp_path / "e.pt"))
    _assert_same(got, _numpy(t))


def _views():
    base = torch.arange(60, dtype=torch.float32).reshape(6, 10)
    return {
        "transposed": base.t(),
        "strided": base[1:5, ::3],
        "expanded": torch.arange(4.0).reshape(4, 1).expand(4, 6),
        "narrow": base.narrow(1, 4, 5),
        "big_transposed": torch.randn(300, 257, dtype=torch.float64).t(),
    }


@pytest.mark.parametrize("name", list(_views()))
def test_views_are_gathered_like_torch(tmp_path, name):
    t = _views()[name]
    path = tmp_path / "v.pt"
    torch.save(t, path)
    got, _ = native.read_pt(str(path))
    _assert_same(got, _numpy(torch.load(path, weights_only=True)))
    got, _ = native.read_pt(str(path), None, (slice(None, None, -2), Ellipsis))
    _assert_same(got, _numpy(torch.load(path, weights_only=True))[::-2])


def test_shared_storage_dict_and_nested_containers(tmp_path):
    s = torch.arange(10, dtype=torch.int64)
    obj = {"a": s[2:6], "b": s[::3], "c": [s[:2], (s[7:], torch.tensor(1.5))], "tag": "x", "n": 3}
    path = tmp_path / "d.pt"
    torch.save(obj, path)
    oracle = torch.load(path, weights_only=True)
    names = {r[0]: r for r in native.list_pt(str(path))}
    assert names["a"][1:3] == ("int64", (4,)) and names["b"][3] == (3,)
    for p in ["a", "b", "c/0", "c/1/0", "c/1/1"]:
        got, _ = native.read_pt(str(path), p)
        _assert_same(got, _numpy(_get(oracle, p)))


def test_strided_window_over_a_large_storage(tmp_path):
    t = torch.randn(512, 512)[::7, 3::5]
    path = tmp_path / "w.pt"
    torch.save(t, path)
    got, _ = native.read_pt(str(path), None, (slice(10, 40), slice(None, None, -3)))
    _assert_same(got, _numpy(torch.load(path, weights_only=True))[10:40, ::-3])


def test_parameter_and_state_dict_match_torch(tmp_path):
    lin = torch.nn.Linear(3, 2)
    path = tmp_path / "sd.pt"
    torch.save(lin.state_dict(), path)
    oracle = torch.load(path, weights_only=True)
    for k in oracle:
        got, attrs = native.read_pt(str(path), k)
        _assert_same(got, _numpy(oracle[k]))
        assert attrs["requires_grad"] is False
    p = tmp_path / "param.pt"
    torch.save(torch.nn.Parameter(torch.randn(2, 2)), p)
    got, attrs = native.read_pt(str(p))
    _assert_same(got, _numpy(torch.load(p, weights_only=True)))
    assert native.list_pt(str(p)) == [("", "float32", (2, 2), (2, 1))]


def test_into_writes_the_caller_buffer(tmp_path):
    t = torch.randn(4, 6, dtype=torch.float32).t()
    path = tmp_path / "i.pt"
    torch.save(t, path)
    out = np.zeros((4, 4), dtype=np.float32)
    native.read_pt_into(str(path), None, out, (slice(1, 5), Ellipsis))
    _assert_same(out, _numpy(torch.load(path, weights_only=True))[1:5])


def _rewrite(src, dst, *, deflate=False, edit=None):
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if edit and info.filename.endswith(edit[0]):
                data = edit[1](data)
            kind = (
                zipfile.ZIP_DEFLATED
                if deflate and "/data/" in info.filename
                else zipfile.ZIP_STORED
            )
            zout.writestr(info.filename, data, compress_type=kind)


def test_deflated_storage_matches_torch(tmp_path):
    t = torch.randn(64, 33)[:, ::2]
    src, dst = tmp_path / "s.pt", tmp_path / "z.pt"
    torch.save(t, src)
    _rewrite(src, dst, deflate=True)
    got, _ = native.read_pt(str(dst), None, (slice(3, 9), Ellipsis))
    _assert_same(got, _numpy(torch.load(dst, weights_only=True))[3:9])


def test_deflated_storage_reads_into_the_caller_buffer(tmp_path):
    t = torch.randn(64, 33)[:, ::2]
    src, dst = tmp_path / "s.pt", tmp_path / "z.pt"
    torch.save(t, src)
    _rewrite(src, dst, deflate=True)
    expect = _numpy(torch.load(dst, weights_only=True))
    out = np.zeros((6, 17), dtype=np.float32)
    native.read_pt_into(str(dst), None, out, (slice(3, 9), Ellipsis))
    _assert_same(out, expect[3:9])
    whole = np.zeros(expect.shape, dtype=np.float32)
    native.read_pt_into(str(dst), None, whole)
    _assert_same(whole, expect)


@pytest.mark.parametrize("out_dtype, out_shape", [(np.float64, (6, 17)), (np.float32, (5, 17))])
def test_deflated_into_rejects_a_wrong_dtype_or_shape(tmp_path, out_dtype, out_shape):
    src, dst = tmp_path / "s.pt", tmp_path / "z.pt"
    torch.save(torch.randn(64, 33)[:, ::2], src)
    _rewrite(src, dst, deflate=True)
    with pytest.raises(ValueError):
        native.read_pt_into(
            str(dst), None, np.zeros(out_shape, dtype=out_dtype), (slice(3, 9), Ellipsis)
        )


def test_big_endian_storage_and_legacy_files_raise(tmp_path):
    t = torch.arange(4, dtype=torch.int32)
    src, dst = tmp_path / "b.pt", tmp_path / "be.pt"
    torch.save(t, src)
    _rewrite(src, dst, edit=("/byteorder", lambda _: b"big"))
    with pytest.raises(NotImplementedError, match="big"):
        native.read_pt(str(dst))
    legacy = tmp_path / "legacy.pt"
    torch.save(t, legacy, _use_new_zipfile_serialization=False)
    with pytest.raises(NotImplementedError, match="legacy"):
        native.read_pt(str(legacy))


def test_rejects_a_missing_key_and_a_non_tensor_leaf(tmp_path):
    path = tmp_path / "k.pt"
    torch.save({"a": torch.zeros(2), "x": 1}, path)
    with pytest.raises(KeyError, match="missing"):
        native.read_pt(str(path), "b")
    with pytest.raises(KeyError, match="not a tensor"):
        native.read_pt(str(path), "x")
    assert [r[0] for r in native.list_pt(str(path))] == ["a"]


def test_an_expanded_view_larger_than_its_storage_is_capped(tmp_path):
    # One stored element viewed as 2^17 x 2^17 float32: a 1 KB file asking for 64 GiB.
    p = tmp_path / "huge.pt"
    torch.save(torch.full((1,), 3.0).expand(1 << 17, 1 << 17), p)
    with pytest.raises(ValueError, match="expands a 4-byte storage"):
        native.read_pt(str(p), None)
    got = native.read_pt(str(p), None, (0, slice(0, 5)))[0]
    np.testing.assert_array_equal(got, np.full(5, 3.0, np.float32))
    assert native.list_pt(str(p))[0][2] == (1 << 17, 1 << 17)


def test_every_listed_path_reads_back_its_tensor_under_str_int_key_forms(tmp_path):
    a, b, c, d, e = (torch.full((2,), float(i)) for i in range(5))
    obj = {
        "1": a,
        1: "data",
        "01": b,
        2: {"x": c},
        -3: d,
        "meta": {"1": "s", 1: "t"},
        "n": [{"k": (e,)}],
    }
    path = tmp_path / "keys.pt"
    torch.save(obj, path)
    listed = [r[0] for r in native.list_pt(str(path))]
    assert listed == ["1", "01", "2/x", "-3", "n/0/k/0"]
    for p, want in zip(listed, (a, b, c, d, e), strict=True):
        _assert_same(native.read_pt(str(path), p)[0], _numpy(want))
    with pytest.raises(KeyError, match="missing"):
        native.read_pt(str(path), "02")


def test_an_int_key_is_not_reached_by_another_rendering(tmp_path):
    path = tmp_path / "k.pt"
    torch.save({"01": torch.zeros(2), 1: torch.ones(2)}, path)
    assert [r[0] for r in native.list_pt(str(path))] == ["01", "1"]
    _assert_same(native.read_pt(str(path), "01")[0], np.zeros(2, np.float32))
    _assert_same(native.read_pt(str(path), "1")[0], np.ones(2, np.float32))
    torch.save({1: torch.ones(2)}, path)
    for key in ("01", "+1"):
        with pytest.raises(KeyError, match="missing"):
            native.read_pt(str(path), key)
    torch.save({"1": torch.zeros(2), 1: torch.ones(2)}, path)
    with pytest.raises(KeyError, match="share the path"):
        native.list_pt(str(path))
    with pytest.raises(KeyError, match="share the path"):
        native.read_pt(str(path), "1")
