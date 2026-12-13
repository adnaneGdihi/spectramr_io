"""The one dispatch point: the batch's device picks the backend, and nothing reaches the host
behind the caller's back."""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import dispatch  # noqa: E402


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

from pathlib import Path  # noqa: E402

from spectramr_io import _native, coverage  # noqa: E402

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


# ---- the CUDA ratchet ---------------------------------------------------------------------


def test_the_op_table_names_a_cpu_and_a_cuda_path_per_op_and_holds_the_ratchet():
    assert coverage.violations() == []
    assert len(coverage.MISSING_CUDA) <= coverage.CEILING


def test_planted_op_without_cuda_and_without_a_row_is_red():
    ops = {**coverage.TENSOR_OPS, "t:x": {"cpu": "f"}}
    assert any("t:x: no CUDA entry" in v for v in coverage.violations(ops, {}, 1))


def test_planted_row_for_an_op_with_a_cuda_path_is_red():
    ops = {"t:x": {"cpu": "f", "cuda": "g"}}
    assert any("has a CUDA path" in v for v in coverage.violations(ops, {"t:x": "why"}, 1))


def test_planted_row_over_the_ceiling_is_red():
    ops = {"t:x": {"cpu": "f"}}
    assert coverage.violations(ops, {"t:x": "why"}, 1) == []
    assert any("over the ceiling" in v for v in coverage.violations(ops, {"t:x": "why"}, 0))


def test_planted_row_without_a_reason_or_op_is_red():
    ops = {"t:x": {"cpu": "f"}}
    assert any("without a reason" in v for v in coverage.violations(ops, {"t:x": ""}, 1))
    assert any("not in TENSOR_OPS" in v for v in coverage.violations(ops, {"t:y": "r"}, 2))
