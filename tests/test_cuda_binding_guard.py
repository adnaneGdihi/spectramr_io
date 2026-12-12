"""The CUDA bindings hold every tensor to the call in Rust: a short view of a larger cached block,
a non-contiguous slice, a wrong dtype or a tensor on another device raises before anything is
enqueued, whatever the Python wrapper checked."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
from spectramr_io import _native, gpu  # noqa: E402

torch = pytest.importorskip("torch")

GPU = pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
REG, SEED, SHAPE = "physics_registry", 20261211, [2, 4, 16, 16]


def _call(x, out, *, shape=SHAPE, dtype="complex64", ws=None, **kw):
    gpu.init()
    dev = x.device.index
    n = _native.gpu_degrade_workspace(REG, "gibbs", shape, dtype, dev, 0.5, SEED)
    ws = torch.empty(n, dtype=torch.uint8, device=x.device) if ws is None else ws
    stream = torch.cuda.current_stream(x.device).cuda_stream
    _native.gpu_degrade(REG, "gibbs", dev, stream, x, out, shape, dtype, 0.5, SEED, ws, **kw)


@GPU
def test_a_short_view_of_a_larger_block_is_refused() -> None:
    big = torch.zeros(4 * 2 * 4 * 16 * 16, dtype=torch.complex64, device="cuda")
    x = big[: 2 * 4 * 16 * 8]  # half the batch, inside one cached segment
    out = torch.empty(SHAPE, dtype=torch.complex64, device="cuda")
    with pytest.raises(ValueError, match="x: the tensor holds 8192 bytes, the call needs 16384"):
        _call(x, out)


@GPU
def test_a_non_contiguous_slice_is_refused() -> None:
    t = torch.zeros([2, 4, 16, 32], dtype=torch.complex64, device="cuda")
    x = t[..., ::2]
    out = torch.empty(SHAPE, dtype=torch.complex64, device="cuda")
    with pytest.raises(ValueError, match="x: not contiguous"):
        _call(x, out)


@GPU
def test_a_dtype_other_than_the_declared_one_is_refused() -> None:
    x = torch.zeros(SHAPE, dtype=torch.complex64, device="cuda")
    out = torch.empty(SHAPE, dtype=torch.complex128, device="cuda")
    with pytest.raises(ValueError, match="out: dtype <c16, the call declares <c8"):
        _call(x, out)


@GPU
def test_a_short_workspace_is_refused() -> None:
    x = torch.zeros(SHAPE, dtype=torch.complex64, device="cuda")
    out = torch.empty_like(x)
    with pytest.raises(ValueError, match="workspace of 8 bytes"):
        _call(x, out, ws=torch.empty(8, dtype=torch.uint8, device="cuda"))


@GPU
def test_a_well_formed_call_still_runs() -> None:
    x = torch.randn(SHAPE, dtype=torch.complex64, device="cuda")
    out = torch.empty_like(x)
    _call(x, out)
    torch.cuda.synchronize()
    assert torch.isfinite(torch.view_as_real(out)).all()


def _transform(x, out, *, shape=None, ws=None, status=None, name="Gamma"):
    gpu.init()
    shape = list(x.shape) if shape is None else shape
    per = [{"gamma": 0.7, "invert": False, "include": None, "exclude": None}] * shape[0]
    dev = x.device.index
    n = _native.gpu_transform_workspace(name, shape, per, dev)
    ws = torch.empty(max(n, 1), dtype=torch.uint8, device=x.device) if ws is None else ws
    stream = torch.cuda.current_stream(x.device).cuda_stream
    _native.gpu_transform(name, dev, stream, x, out, shape, per, ws, status=status)


T5 = [2, 1, 8, 8, 4]


@GPU
def test_gpu_transform_refuses_a_short_view_of_a_larger_block() -> None:
    big = torch.zeros(4 * 8 * 8 * 4, dtype=torch.float32, device="cuda")
    x = big[: 8 * 8 * 4].view(1, 1, 8, 8, 4)  # one item's worth, the call declares two
    out = torch.empty(T5, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="x: the tensor holds 1024 bytes, the call needs 2048"):
        _transform(x, out, shape=T5)


@GPU
def test_gpu_transform_refuses_a_short_out_a_non_contiguous_x_and_a_wrong_dtype() -> None:
    x = torch.rand(T5, device="cuda")
    with pytest.raises(ValueError, match="out: the tensor holds 1024 bytes"):
        _transform(x, torch.empty(1, 1, 8, 8, 4, device="cuda"), shape=T5)
    t = torch.rand([2, 1, 8, 8, 8], device="cuda")
    with pytest.raises(ValueError, match="x: not contiguous"):
        _transform(t[..., ::2], torch.empty(T5, device="cuda"), shape=T5)
    with pytest.raises(ValueError, match="x: dtype <f8, the call declares <f4"):
        _transform(x.double(), torch.empty(T5, device="cuda"), shape=T5)


@GPU
def test_gpu_transform_refuses_overlap_and_short_status_cells() -> None:
    x = torch.rand(T5, device="cuda")
    with pytest.raises(ValueError, match="out overlaps x"):
        _transform(x, x, shape=T5)
    out = torch.empty_like(x)
    cells = torch.empty(2, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="status: the tensor holds 8 bytes"):
        _transform(x, out, shape=T5, status=cells)


@GPU
def test_gpu_transform_well_formed_still_runs() -> None:
    x = torch.rand(T5, device="cuda")
    out = torch.empty_like(x)
    _transform(x, out)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()



@GPU
def test_the_status_record_is_a_checked_tensor() -> None:
    x = torch.zeros(SHAPE, dtype=torch.complex64, device="cuda")
    out = torch.empty_like(x)
    short = torch.zeros(10, dtype=torch.int32, device="cuda")[:4]
    with pytest.raises(ValueError, match="record: the tensor holds 16 bytes, the call needs 40"):
        _call(x, out, record=(short, 1, 1))
    with pytest.raises(ValueError, match="record: dtype <i8"):
        _call(x, out, record=(torch.zeros(10, dtype=torch.int64, device="cuda"), 1, 1))
    with pytest.raises(ValueError, match="record: not a CUDA tensor"):
        _call(x, out, record=(short.data_ptr(), 1, 1))  # a raw address is no longer taken


@GPU
def test_a_bfloat16_tensor_is_named_from_its_dtype() -> None:
    # torch exports bfloat16 as typestr <V2; the plan's dtype check must still see "bfloat16".
    from spectramr_io import gpu_stage

    x = torch.rand((2, 2, 6, 40, 2), device="cuda").to(torch.bfloat16)
    alt = torch.rand((2, 1, 6, 40, 2), device="cuda")
    opts = {
        "acceleration": 4.0,
        "center_fraction": 0.08,
        "mode": "same",
        "seed": 3,
        "pattern": "cartesian_1d",
    }
    batch = {"input": x, "input_alt": alt, "file_id": ["a", "b"]}
    dev = gpu_stage.stage("ComplementaryRepMasking", batch, opts).check()
    assert dev["input"].is_cuda  # ran: not refused as an unnamed dtype
