"""The one dispatch point: the batch's device picks the backend, and nothing reaches the host
behind the caller's back."""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import dispatch


def test_a_cpu_batch_runs_the_host_path_and_stamps_it():
    prov: dict = {}
    batch = {"input": torch.zeros(1, 1, 4, 4, 1)}
    out = dispatch.apply("Ghosting", batch, {}, host=lambda b: {**b, "ran": True}, provenance=prov)
    assert out["ran"] and prov == {"backends": {"Ghosting": "cpu"}}


def test_a_cpu_batch_without_a_host_path_raises():
    with pytest.raises(ValueError, match="pass host="):
        dispatch.apply("Ghosting", {"input": torch.zeros(1)}, {})


def test_mixed_devices_and_tensorless_batches_raise():
    meta = torch.zeros(1, device="meta")
    with pytest.raises(ValueError, match="mixes devices"):
        dispatch.device_type({"a": torch.zeros(1), "b": meta})
    with pytest.raises(ValueError, match="no tensor"):
        dispatch.device_type({"file_id": ["a"]})


def test_a_device_without_a_backend_raises_naming_the_stage():
    with pytest.raises(NotImplementedError, match="Ghosting: no meta backend"):
        dispatch.apply("Ghosting", {"input": torch.zeros(1, device="meta")}, {})


# ---- S4-A: the op table, the one device resolver, the draw key -----------------------------

from pathlib import Path

from spectramr_io import _native, coverage

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
GOLDEN = Path(__file__).parent / "goldens" / "seed_golden.tsv"


@pytest.fixture
def echo(monkeypatch):
    monkeypatch.setitem(coverage.TENSOR_OPS, "t:echo", {"cpu": "_t_echo"})
    monkeypatch.setattr(_native, "_t_echo", lambda *ts, k=1: (len(ts), k), raising=False)


def test_op_runs_the_host_entry_and_stamps_provenance(echo):
    prov: dict = {}
    out = dispatch.op("t:echo", torch.zeros(2), torch.ones(2), k=5, provenance=prov)
    assert out == (2, 5) and prov == {"backends": {"t:echo": "cpu"}}


def test_op_without_input_tensors_takes_an_explicit_device(echo):
    assert dispatch.op("t:echo", device="cpu") == (0, 1)
    with pytest.raises(ValueError, match="t:echo: no tensor"):
        dispatch.op("t:echo")


def test_unknown_op_raises_naming_it():
    with pytest.raises(KeyError, match="t:nope"):
        dispatch.op("t:nope", torch.zeros(1))


def test_meta_mixed_and_non_tensor_inputs_raise_naming_the_op(echo):
    with pytest.raises(NotImplementedError, match="t:echo: no meta backend"):
        dispatch.op("t:echo", torch.zeros(1, device="meta"))
    with pytest.raises(ValueError, match="t:echo: the call mixes devices"):
        dispatch.op("t:echo", torch.zeros(1), torch.zeros(1, device="meta"))
    with pytest.raises(ValueError, match="t:echo: the call mixes devices"):
        dispatch.op("t:echo", torch.zeros(1), device="meta")
    with pytest.raises(TypeError, match="t:echo: expected tensors"):
        dispatch.op("t:echo", [1.0])


def test_an_input_requiring_grad_raises(echo):
    with pytest.raises(ValueError, match="t:echo: an input requires grad"):
        dispatch.op("t:echo", torch.zeros(1, requires_grad=True))


def test_frame_refuses_a_cpu_device():
    with pytest.raises(ValueError, match="needs a CUDA device"):
        dispatch.frame("cpu")


@needs_cuda
def test_the_two_stream_spellings_agree_and_frame_uses_the_raw_one():
    dev = torch.device("cuda", 0)
    for s in (torch.cuda.current_stream(dev), torch.cuda.Stream(dev)):
        with torch.cuda.stream(s):
            ordinal, raw = dispatch.frame(dev)
            assert (ordinal, raw) == (0, torch.cuda.current_stream(dev).cuda_stream)


@needs_cuda
def test_require_cuda_applies_the_lazy_conj_and_neg_flags():
    z = torch.tensor([1 + 2j, 3 - 4j], device="cuda")
    for lazy in (z.conj(), z.conj().imag):
        got = dispatch.require_cuda(lazy)
        assert not got.is_conj() and not got.is_neg()
        assert torch.equal(got, lazy)


@needs_cuda
def test_a_cuda_tensor_of_an_op_without_a_cuda_entry_raises(monkeypatch, echo):
    x = torch.zeros(1, device="cuda")
    with pytest.raises(NotImplementedError, match="t:echo has no cuda path"):
        dispatch.op("t:echo", x)


def _golden_rows():
    rows = [r.split("\t") for r in GOLDEN.read_text().splitlines() if not r.startswith("#")]
    return [(int(r[0]), int(r[1]), bytes.fromhex(r[2]).decode(), r[3]) for r in rows]


def test_draw_key_is_the_binding_and_one_golden_row():
    seed, root, name, items = next(r for r in _golden_rows() if r[3].startswith("i1,s"))
    scope = [int(i[1:]) if i[0] == "i" else bytes.fromhex(i[1:]).decode()
             for i in items.split(",")]
    assert _native.derive_seed(root, name, scope) == seed
    key = dispatch.DrawKey(42, "train", "Ghosting", 3, "f7", "1")
    role = _native.plane_role_seed(42, "train")
    assert key.seed() == _native.plane_draw_seed(role, 3, "f7", "Ghosting", "1")
    assert key.seed() == _native.derive_seed(role, "data_sample", ["plane|3|f7|Ghosting|1"])
    assert key.seed() != dispatch.DrawKey(42, "train", "Ghosting", 3, "f7", "2").seed()


# ---- the CUDA invariant -------------------------------------------------------------------


def test_every_op_row_names_a_cpu_and_a_cuda_path():
    assert coverage.violations() == []


def test_planted_op_without_cuda_is_red():
    ops = {**coverage.TENSOR_OPS, "t:x": {"cpu": "f"}}
    assert coverage.violations(ops) == ["t:x: no cuda entry"]


def test_planted_op_without_cpu_is_red():
    ops = {**coverage.TENSOR_OPS, "t:y": {"cuda": "g"}}
    assert coverage.violations(ops) == ["t:y: no cpu entry"]


def test_place_on_keeps_a_same_device_argument_and_refuses_any_other_pairing():
    x, t = torch.zeros(2), torch.ones(2)
    assert dispatch.place_on(t, x) is t
    with pytest.raises(ValueError, match=r"^op_x: w on meta for x on cpu$"):
        dispatch.place_on(torch.ones(2, device="meta"), x, op="op_x", name="w")
    with pytest.raises(ValueError, match="w on cpu for x on meta"):
        dispatch.place_on(t, torch.zeros(2, device="meta"), op="op_x", name="w")


# ---- helpers that read the device for a caller -----------------------------------------------

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


@pytest.mark.parametrize("device", DEVICES)
def test_by_backend_takes_the_value_of_the_device_and_refuses_one_without(device):
    x = torch.zeros(1, device=device)
    assert dispatch.by_backend(x, {"cpu": 250, "cuda": 1000}) == {"cpu": 250, "cuda": 1000}[device]
    with pytest.raises(NotImplementedError, match=rf"no value for the {device} backend"):
        dispatch.by_backend(x, {"tpu": 1})
    with pytest.raises(NotImplementedError, match="no meta backend"):
        dispatch.by_backend(torch.zeros(1, device="meta"), {"meta": 1})


@pytest.mark.parametrize("device", DEVICES)
def test_exact_products_leaves_float32_alone_and_restores_what_was_set(device):
    a = torch.rand(8, 8, device=device, generator=torch.Generator(device).manual_seed(1))
    want, flags = a @ a, torch.backends.cuda.matmul
    before = flags.allow_tf32
    try:
        flags.allow_tf32 = True
        with torch.autocast(device, dtype=torch.bfloat16):
            assert (a @ a).dtype == torch.bfloat16  # what the guard keeps out
            with dispatch.exact_products(a):
                assert not flags.allow_tf32
                got = a @ a
            assert flags.allow_tf32 and (a @ a).dtype == torch.bfloat16
        assert got.dtype == torch.float32 and torch.equal(got, want)
        with pytest.raises(RuntimeError, match="planted"), dispatch.exact_products(a):
            raise RuntimeError("planted")
        assert flags.allow_tf32
    finally:
        flags.allow_tf32 = before


def test_exact_products_does_not_need_the_autocast_query_of_one_device(monkeypatch):
    """Before torch 2.4 ``is_autocast_enabled`` takes no argument."""
    assert not torch.backends.cuda.matmul.allow_tf32
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda: False)
    with dispatch.exact_products(torch.ones(1)):
        pass
