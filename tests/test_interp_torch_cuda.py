"""``resample:interpolate`` and ``resample:grid_sample`` on CUDA run torch's kernels: the table
names them, they are torch's own values on the device, they stay near the host owner, nearest is
bitwise the host for any dtype, and the refusals are the host op's."""

from __future__ import annotations

import pytest

nat = pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from spectramr_io import coverage, dispatch, gpu, resample_ops  # noqa: E402
from test_resample_ops import _gs_case, _rand  # noqa: E402

CUDA = gpu.available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device and a --features cuda wheel")
INTERP, GS = "resample:interpolate", "resample:grid_sample"


def test_the_table_names_the_torch_entries():
    assert coverage.TENSOR_OPS[INTERP]["cuda"] is resample_ops.resample_interpolate_torch
    assert coverage.TENSOR_OPS[GS]["cuda"] is resample_ops.resample_grid_sample_torch
    assert coverage.violations() == []


@needs_cuda
@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
@pytest.mark.parametrize("ac", [False, True])
def test_interpolate_is_torchs_on_the_device_and_near_the_host(mode, ac):
    x = _rand(2, 3, 17, 23)
    prov: dict = {}
    dev = dispatch.op(INTERP, x.cuda(), size=(31, 40), mode=mode, align_corners=ac, provenance=prov)
    assert prov == {"backends": {INTERP: "cuda"}} and dev.is_cuda
    assert torch.equal(dev, F.interpolate(x.cuda(), size=(31, 40), mode=mode, align_corners=ac))
    host = dispatch.op(INTERP, x, size=(31, 40), mode=mode, align_corners=ac)
    assert (dev.cpu() - host).abs().max() <= 1e-5 * host.abs().max()


@needs_cuda
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.int16, torch.uint8, torch.complex64]
)
def test_nearest_is_bitwise_the_host_for_any_dtype(dtype):
    x = (
        (_rand(1, 2, 9, 11) * 50).to(dtype)
        if not dtype.is_complex
        else torch.complex(_rand(1, 2, 9, 11), _rand(1, 2, 9, 11))
    )
    dev = dispatch.op(INTERP, x.cuda(), size=(14, 25), mode="nearest")
    host = dispatch.op(INTERP, x, size=(14, 25), mode="nearest")
    assert torch.equal(dev.cpu().view(torch.uint8), host.view(torch.uint8))


@needs_cuda
@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("pad", ["zeros", "border"])
@pytest.mark.parametrize("ac", [False, True])
def test_grid_sample_is_torchs_on_the_device_and_near_the_host(k, pad, ac):
    x, grid = _gs_case(k)
    dev = dispatch.op(GS, x.cuda(), grid.cuda(), padding_mode=pad, align_corners=ac)
    want = F.grid_sample(x.cuda(), grid.cuda(), "bilinear", pad, ac)
    assert torch.equal(dev, want)
    host = dispatch.op(GS, x, grid, padding_mode=pad, align_corners=ac)
    assert (dev.cpu() - host).abs().max() <= 1e-5 * max(host.abs().max().item(), 1.0)


@needs_cuda
def test_the_refusals_are_the_host_ops():
    x = _rand(1, 2, 9, 9)
    with pytest.raises(TypeError, match="bicubic takes float32"):
        dispatch.op(INTERP, x.double().cuda(), size=(4, 4), mode="bicubic")
    with pytest.raises(TypeError, match="bilinear takes float32 or float64"):
        dispatch.op(INTERP, x.to(torch.int16).cuda(), size=(4, 4), mode="bilinear")
    with pytest.raises(ValueError, match="requires grad"):
        dispatch.op(INTERP, x.cuda().requires_grad_(), size=(4, 4))


@needs_cuda
def test_grid_sample_refuses_a_padding_mode_the_host_refuses():
    x, grid = _gs_case(2)
    with pytest.raises(ValueError, match="padding_mode"):
        dispatch.op(GS, x.cuda(), grid.cuda(), padding_mode="reflection")


@needs_cuda
def test_neither_torch_entry_syncs_the_host():
    x = _rand(2, 3, 20, 30).cuda()
    xg, grid = (t.cuda() for t in _gs_case(2))
    for mode in ("bilinear", "bicubic", "nearest"):
        dispatch.op(INTERP, x, size=(8, 9), mode=mode)  # warm the pinned allocator
    dispatch.op(GS, xg, grid)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for mode in ("bilinear", "bicubic", "nearest"):
            dispatch.op(INTERP, x, size=(8, 9), mode=mode)
        dispatch.op(GS, xg, grid, padding_mode="border", align_corners=True)
    finally:
        torch.cuda.set_sync_debug_mode("default")
