"""``transform:fourier_shift`` with the shifts as a tensor: on ``x``'s device the CUDA entry reads
them in place (no host sync) and is bitwise the same rows given on the host; a host tensor is
staged like host rows; anything else raises by name rather than being copied between devices."""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
from spectramr_io import dispatch, gpu

OP = "transform:fourier_shift"
CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
ROWS = [(0.5, -1.0), (2.0, 0.25), (0.0, 3.0), (-1.375, 0.1), (0.3, 0.7), (4.0, -2.5)]


def _x(dtype, device="cpu"):
    g = torch.Generator().manual_seed(3)
    re, im = (torch.randn(2, 3, 12, 9, generator=g, dtype=torch.float64) for _ in range(2))
    return torch.complex(re, im).to(dtype).to(device)


@needs_cuda
@pytest.mark.parametrize(
    ("dtype", "sdtype"),
    [(torch.complex64, torch.float32), (torch.complex64, torch.float64),
     (torch.complex128, torch.float32), (torch.complex128, torch.float64)],
)  # fmt: skip
def test_device_shifts_are_the_host_rows_bitwise_without_a_sync(dtype, sdtype):
    x = _x(dtype, "cuda")
    t = torch.tensor(ROWS, dtype=sdtype, device="cuda")
    rows = t.cpu().tolist()
    want = dispatch.op(OP, x, shifts=rows)
    dispatch.op(OP, x, shifts=t)  # warm-up: cuFFT plans
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = dispatch.op(OP, x, shifts=t)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(got, want)


@needs_cuda
@pytest.mark.parametrize("hw", [(12, 9), (15, 21), (64, 48)])
@pytest.mark.parametrize(("dtype", "tol"), [(torch.complex64, 1e-5), (torch.complex128, 1e-6)])
def test_the_device_entry_is_the_host_shift(dtype, tol, hw):
    g = torch.Generator().manual_seed(5)
    x = torch.randn(6, *hw, generator=g, dtype=torch.complex128).to(dtype)
    want = dispatch.op(OP, x, shifts=ROWS)
    got = dispatch.op(OP, x.cuda(), shifts=ROWS).cpu()
    assert (got - want).abs().max() <= tol * want.abs().max()
    # Planted: the ramp's sign or centring off moves the image far past the bound.
    assert (
        dispatch.op(OP, x.cuda(), shifts=[(-a, b) for a, b in ROWS]).cpu() - want
    ).abs().max() > 0.01


@needs_cuda
def test_a_host_shifts_tensor_with_device_data_is_staged_like_host_rows():
    x = _x(torch.complex64, "cuda")
    got = dispatch.op(OP, x, shifts=torch.tensor(ROWS, dtype=torch.float64))
    assert torch.equal(got, dispatch.op(OP, x, shifts=ROWS))


@needs_cuda
def test_device_shifts_with_host_data_raise_rather_than_copy():
    with pytest.raises(ValueError, match="shifts on cuda"):
        dispatch.op(OP, _x(torch.complex64), shifts=torch.tensor(ROWS, device="cuda"))


def test_a_host_shifts_tensor_is_the_host_rows_bitwise():
    x = _x(torch.complex64)
    for sdtype in (torch.float32, torch.float64):
        got = dispatch.op(OP, x, shifts=torch.tensor(ROWS, dtype=sdtype))
        rows = torch.tensor(ROWS, dtype=sdtype).tolist()
        assert torch.equal(got, dispatch.op(OP, x, shifts=rows))


@pytest.mark.parametrize(
    ("shifts", "err", "match"),
    [(torch.zeros(5, 2), ValueError, r"6 planes take shifts \(6, 2\)"),
     (torch.zeros(6, 3), ValueError, r"\(6, 2\), got \(6, 3\)"),
     (torch.zeros(6, 2, dtype=torch.int64), TypeError, "real floating"),
     (torch.zeros(6, 2, dtype=torch.complex64), TypeError, "real floating"),
     (torch.zeros(6, 2, requires_grad=True), ValueError, "require grad"),
     ([(0.0, 0.0)] * 5, ValueError, "5 shifts for 6 planes")],
)  # fmt: skip
def test_malformed_shifts_raise_by_name(shifts, err, match):
    with pytest.raises(err, match=match):
        dispatch.op(OP, _x(torch.complex64), shifts=shifts)
