"""Native ``write_pt`` against ``torch.load(weights_only=True)`` and ``torch.save``.

The oracle is torch's own read of the written bytes: the payload must come back bitwise, type for
type, including with ``mmap=True`` (which needs the 64-byte-aligned stored layout). The record names
and alignment are compared with a ``torch.save`` of the same payload. Planted failures: every
refusal names the key path, and a failing write leaves neither a partial file nor a temp sibling.
"""

import struct
import zipfile

import numpy as np
import pytest
from _pt_oracle import DTYPES, base, bits, coil_store, same

torch = pytest.importorskip("torch")
native = pytest.importorskip("spectramr_io", reason="build it first: make -C native develop")


def _roundtrip(tmp_path, payload):
    stamp = native.write_pt(tmp_path / "w.pt", payload)
    loaded = torch.load(tmp_path / "w.pt", weights_only=True)
    same(native.read_pt_dict(tmp_path / "w.pt"), loaded)
    mm = torch.load(tmp_path / "w.pt", weights_only=True, mmap=True)
    same(native.read_pt_dict(tmp_path / "w.pt"), mm)
    return loaded, stamp


def _equal(got, want, path=""):
    """torch's read of the written file equals the payload that was written, bitwise."""
    if isinstance(want, (torch.Tensor, np.ndarray)):
        w = torch.as_tensor(want) if isinstance(want, np.ndarray) else want
        assert got.dtype == w.dtype and got.shape == w.shape, path
        assert bits(got).tobytes() == bits(w).tobytes(), path
    elif isinstance(want, dict):
        assert list(got) == list(want) and type(got) is dict, path
        for k in want:
            _equal(got[k], want[k], f"{path}/{k}")
    elif isinstance(want, (list, tuple)):
        assert type(got) is type(want) and len(got) == len(want), path
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            _equal(g, w, f"{path}/{i}")
    elif isinstance(want, float):
        assert struct.pack("<d", got) == struct.pack("<d", want), path
    else:
        assert type(got) is type(want) and got == want, path


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
def test_every_dtype_round_trips_from_a_torch_tensor(tmp_path, dtype):
    payload = {"x": base(dtype), "scalar": base(dtype, ()), "empty": base(dtype, (0, 3))}
    loaded, _ = _roundtrip(tmp_path, payload)
    _equal(loaded, payload)


@pytest.mark.parametrize(
    "dtype", [d for d in DTYPES if d != torch.bfloat16], ids=lambda d: str(d).split(".")[-1]
)
def test_every_numpy_dtype_round_trips(tmp_path, dtype):
    arrays = {"x": base(dtype).numpy(), "scalar": base(dtype, ()).numpy()}
    loaded, _ = _roundtrip(tmp_path, arrays)
    _equal(loaded, {k: torch.from_numpy(v) for k, v in arrays.items()})


def test_special_float_values_keep_their_bits(tmp_path):
    t = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 1e-45, 6.5e4])
    loaded, _ = _roundtrip(
        tmp_path, {"t": t, "f16": t.half(), "bf": t.bfloat16(), "n": [float("nan")]}
    )
    assert bits(loaded["t"]).tobytes() == bits(t).tobytes()
    assert bits(loaded["bf"]).tobytes() == bits(t.bfloat16()).tobytes()


def test_the_m4raw_coil_map_store_shape(tmp_path):
    store = coil_store()
    loaded, stamp = _roundtrip(tmp_path, store)
    _equal(loaded, store)
    assert stamp["tensors"] == 2 and stamp["device_copied"] == [] and stamp["format"] == "torch_pt"
    assert stamp["bytes"] == (tmp_path / "w.pt").stat().st_size and stamp["archive"] == "w"


def test_the_tensor_reader_and_the_listing_read_a_written_file(tmp_path):
    store = coil_store()
    native.write_pt(tmp_path / "w.pt", store)
    arr, attrs = native.read_pt(tmp_path / "w.pt", "maps")
    assert arr.tobytes() == store["maps"].numpy().tobytes() and attrs["torch_dtype"] == "complex64"
    assert [row[0] for row in native.list_pt(tmp_path / "w.pt")] == ["maps", "extra"]


def test_hardware_warp_artifact_shape(tmp_path):
    g = torch.Generator().manual_seed(1)
    art = {"points": torch.randn(37, 3, generator=g), "residual": torch.randn(37, generator=g)}
    loaded, _ = _roundtrip(tmp_path, art)
    _equal(loaded, art)


def test_plain_values_nest_and_keep_their_types(tmp_path):
    payload = {
        "i": [
            0,
            1,
            255,
            256,
            65535,
            65536,
            2**31 - 1,
            2**31,
            -1,
            -(2**31),
            -(2**31) - 1,
            2**62,
            -(2**63),
        ],
        "f": [0.0, -0.0, 1.5, 1e300, float("inf")],
        "s": ["", "a", "unicodé ✓", "x" * 70000],
        "b": [True, False, None],
        "t": (),
        "t1": (1,),
        "t3": (1, 2, 3),
        "t4": (1, 2, 3, 4),
        "e": {},
        "l": [],
        "nest": {"a": [{"b": (1, ["c"])}]},
        1: "int key",
        -5: [1],
        2**40: None,
        "long": list(range(2500)),
        "wide": {str(i): i for i in range(2500)},
    }
    loaded, _ = _roundtrip(tmp_path, payload)
    _equal(loaded, payload)


def test_numpy_scalars_become_python_scalars(tmp_path):
    payload = {"a": np.float32(1.5), "b": np.int64(7), "c": np.bool_(True), "d": np.float64(2.5)}
    loaded, _ = _roundtrip(tmp_path, payload)
    assert loaded == {"a": 1.5, "b": 7, "c": True, "d": 2.5}
    assert [type(v) for v in loaded.values()] == [float, int, bool, float]


def test_a_big_store_is_written_and_read(tmp_path):
    store = {"maps": base(torch.complex64, (16, 256, 256)), "meta": {"n": 16}}
    loaded, _ = _roundtrip(tmp_path, store)
    _equal(loaded, store)


def test_non_contiguous_leaves_are_written_contiguous_and_listed(tmp_path):
    t = torch.arange(24.0).reshape(4, 6)
    a = np.arange(24.0).reshape(4, 6)
    payload = {"t": t.T, "step": t[:, ::2], "a": a.T, "ok": t, "neg": a[::-1]}
    loaded, stamp = _roundtrip(tmp_path, payload)
    for k, v in payload.items():
        want = (
            torch.as_tensor(np.ascontiguousarray(v))
            if isinstance(v, np.ndarray)
            else v.contiguous()
        )
        _equal(loaded[k], want)
        assert loaded[k].is_contiguous()
    assert stamp["made_contiguous"] == ["t", "step", "a", "neg"]


def test_big_endian_requires_grad_and_conjugate_leaves(tmp_path):
    z = base(torch.complex64, (3, 4))
    payload = {
        "be": np.arange(5, dtype=">f4"),
        "grad": torch.ones(3, requires_grad=True),
        "conj": z.conj(),
    }
    loaded, _ = _roundtrip(tmp_path, payload)
    assert bits(loaded["be"]).tobytes() == np.arange(5, dtype="<f4").tobytes()
    assert not loaded["grad"].requires_grad
    _equal(loaded["conj"], z.conj().resolve_conj())


def test_record_layout_matches_torch_save(tmp_path):
    payload = {"a": base(torch.complex64, (2, 3)), "b": base(torch.uint16, (4,)), "m": {"k": 1}}
    native.write_pt(tmp_path / "x.pt", payload)
    torch.save(payload, tmp_path / "ref.pt")
    mine = zipfile.ZipFile(tmp_path / "x.pt")
    ref = zipfile.ZipFile(tmp_path / "ref.pt")
    names = lambda z, stem: [n.replace(stem, "ARCHIVE", 1) for n in z.namelist()]  # noqa: E731
    assert names(mine, "x/") == names(ref, "ref/")
    for n in mine.namelist():
        r = n.replace("x/", "ref/", 1)
        if n.endswith(("data.pkl", "serialization_id")):
            continue
        assert mine.read(n) == ref.read(r), n
    assert len(mine.read("x/.data/serialization_id")) == 40
    raw = (tmp_path / "x.pt").read_bytes()
    for info in mine.infolist():
        name_len, extra_len = struct.unpack_from("<HH", raw, info.header_offset + 26)
        assert (info.header_offset + 30 + name_len + extra_len) % 64 == 0, info.filename
        assert info.compress_type == zipfile.ZIP_STORED
    assert mine.testzip() is None


def test_the_archive_folder_is_the_file_stem(tmp_path):
    stamp = native.write_pt(tmp_path / "2022_T1.coil.pt", {"a": torch.ones(1)})
    assert stamp["archive"] == "2022_T1.coil"
    assert zipfile.ZipFile(tmp_path / "2022_T1.coil.pt").namelist()[0] == "2022_T1.coil/data.pkl"


def test_a_parent_directory_is_created_and_an_existing_file_replaced(tmp_path):
    native.write_pt(tmp_path / "d" / "e" / "w.pt", {"a": torch.ones(1)})
    native.write_pt(tmp_path / "d" / "e" / "w.pt", {"a": torch.zeros(2)})
    assert torch.load(tmp_path / "d" / "e" / "w.pt", weights_only=True)["a"].shape == (2,)
    assert [p.name for p in (tmp_path / "d" / "e").iterdir()] == ["w.pt"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_cuda_tensor_is_copied_to_the_host_and_stamped(tmp_path):
    host = base(torch.complex64, (3, 4))
    payload = {
        "maps": host.cuda(),
        "meta": {"inner": host.cuda()},
        "cpu": host,
        "half": host.real.half().cuda(),
    }
    loaded, stamp = _roundtrip(tmp_path, payload)
    assert stamp["device_copied"] == ["maps", "meta/inner", "half"]
    _equal(loaded["maps"], host)
    _equal(loaded["meta"]["inner"], host)
    assert loaded["half"].device.type == "cpu"


def test_a_cpu_only_payload_lists_no_device_copy(tmp_path):
    assert native.write_pt(tmp_path / "a.pt", {"a": torch.ones(1)})["device_copied"] == []


# --- refusals --------------------------------------------------------------------------------


@pytest.mark.parametrize("payload", [[1, 2], torch.ones(2), np.ones(2), "s", None, (1,)], ids=repr)
def test_a_non_dict_top_level_is_refused(tmp_path, payload):
    with pytest.raises(TypeError, match="dict payload"):
        native.write_pt(tmp_path / "w.pt", payload)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("payload", "where", "what"),
    [
        ({"meta": {"bad": {1, 2}}}, "meta/bad", "set"),
        ({"l": [1, object()]}, "l/1", "object"),
        ({"c": 1 + 2j}, "c", "complex"),
        ({"b": b"bytes"}, "b", "bytes"),
        ({"m": {"a": np.array(["x"])}}, "m/a", "<U1"),
        ({"m": np.array([object()])}, "m", "object"),
        ({"s": torch.ones(2).to_sparse()}, "s", "sparse"),
        ({"m": np.zeros(2, dtype="datetime64[s]")}, "m", "datetime64"),
        ({"c": torch.view_as_complex(torch.zeros(2, 2).half())}, "c", "complex32"),
        ({"q": torch.ones(2).to(torch.float8_e4m3fn)}, "q", "float8"),
    ],
)
def test_an_unsupported_value_is_refused_naming_its_key_path(tmp_path, payload, where, what):
    with pytest.raises(TypeError) as e:
        native.write_pt(tmp_path / "w.pt", payload)
    assert where in str(e.value) and what in str(e.value)
    assert list(tmp_path.iterdir()) == []


def test_bad_keys_and_ranges_are_refused(tmp_path):
    with pytest.raises(TypeError, match=r"m: a dict key must be str or int, got float"):
        native.write_pt(tmp_path / "w.pt", {"m": {1.5: 1}})
    with pytest.raises(TypeError, match="got bool"):
        native.write_pt(tmp_path / "w.pt", {"m": {True: 1}})
    with pytest.raises(ValueError, match=r"n: the int .* does not fit 64 bits"):
        native.write_pt(tmp_path / "w.pt", {"n": 2**64})
    with pytest.raises(ValueError, match="UTF-8"):
        native.write_pt(tmp_path / "w.pt", {"s": "\ud800"})
    assert list(tmp_path.iterdir()) == []


def test_a_cyclic_or_too_deep_payload_is_refused(tmp_path):
    a = {}
    a["self"] = a
    with pytest.raises(ValueError, match="cyclic"):
        native.write_pt(tmp_path / "w.pt", a)
    deep = cur = {}
    for _ in range(70):
        cur["n"] = {}
        cur = cur["n"]
    with pytest.raises(ValueError, match="nest deeper"):
        native.write_pt(tmp_path / "w.pt", deep)
    ok = cur = {}
    for _ in range(60):
        cur["n"] = {}
        cur = cur["n"]
    native.write_pt(tmp_path / "w.pt", ok)
    assert native.read_pt_dict(tmp_path / "w.pt") == ok


# --- atomicity -------------------------------------------------------------------------------


def test_a_parent_that_is_a_file_raises_and_leaves_nothing(tmp_path):
    (tmp_path / "blocker").write_bytes(b"x")
    with pytest.raises(OSError, match="blocker"):
        native.write_pt(tmp_path / "blocker" / "w.pt", {"a": torch.ones(1)})
    assert [p.name for p in tmp_path.iterdir()] == ["blocker"]
    assert (tmp_path / "blocker").read_bytes() == b"x"


def test_a_failed_publish_removes_its_temp_file(tmp_path):
    (tmp_path / "w.pt").mkdir()
    with pytest.raises(OSError, match=r"w\.pt"):
        native.write_pt(tmp_path / "w.pt", {"a": torch.ones(4)})
    assert [p.name for p in tmp_path.iterdir()] == ["w.pt"]


def test_a_refused_payload_leaves_the_existing_file_untouched(tmp_path):
    native.write_pt(tmp_path / "w.pt", {"a": torch.ones(3)})
    before = (tmp_path / "w.pt").read_bytes()
    with pytest.raises(TypeError, match="x/y"):
        native.write_pt(tmp_path / "w.pt", {"a": torch.zeros(3), "x": {"y": {1}}})
    assert (tmp_path / "w.pt").read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["w.pt"]
