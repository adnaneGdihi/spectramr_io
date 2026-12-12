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


def _call(x, out, *, shape=SHAPE, dtype="complex64", ws=None):
    gpu.init()
    dev = x.device.index
    n = _native.gpu_degrade_workspace(REG, "gibbs", shape, dtype, dev, 0.5, SEED)
    ws = torch.empty(n, dtype=torch.uint8, device=x.device) if ws is None else ws
    stream = torch.cuda.current_stream(x.device).cuda_stream
    _native.gpu_degrade(REG, "gibbs", dev, stream, x, out, shape, dtype, 0.5, SEED, ws)


@GPU
def test_a_short_view_of_a_larger_block_is_refused() -> None:
    big = torch.zeros(4 * 2 * 4 * 16 * 16, dtype=torch.complex64, device="cuda")
    x = big[: 2 * 4 * 16 * 8]  # half the batch, inside one cached segment
    out = torch.empty(SHAPE, dtype=torch.complex64, device="cuda")
    with pytest.raises(ValueError, match="x: the tensor holds 16384 bytes, the call needs 32768"):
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
