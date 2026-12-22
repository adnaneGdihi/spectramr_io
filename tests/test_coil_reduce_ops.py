"""The ``coils:rss``, ``coils:magnitude``, ``coils:mask_covariance`` and
``coils:coil_subset_keep`` rows on CPU and CUDA against the torch expression of each.

Bound: float32 rtol 1e-5, atol 1e-6 (the covariance and the keep set are exact). The device path
never synchronises the host.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spectramr_io")
from spectramr_io import coil_reduce_ops as ops
from spectramr_io import coverage, gpu

needs_cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
DEVICES = ["cpu", pytest.param("cuda", marks=needs_cuda)]


def rand(shape, dtype=torch.complex64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=dtype, generator=g)


def close(got, want):
    assert got.shape == want.shape and got.dtype == want.dtype and got.device == want.device
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_every_row_has_both_backends():
    rows = {ops.RSS, ops.MAGNITUDE, ops.MASK_COV, ops.SUBSET_KEEP}
    assert rows <= set(coverage.TENSOR_OPS)
    assert coverage.violations() == []


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.complex64, torch.float32])
@pytest.mark.parametrize(("shape", "axis"), [((2, 17, 9, 7), 1), ((20, 5, 4), 0), ((3, 4, 6), -1)])
def test_rss(device, dtype, shape, axis):
    x = rand(shape, dtype).to(device)
    for keepdim in (True, False):
        prov: dict = {}
        got = ops.rss(x, axis, keepdim, provenance=prov)
        close(got, x.abs().square().sum(axis, keepdim=keepdim).sqrt())
        assert prov["backends"] == {ops.RSS: device}


@pytest.mark.parametrize("device", DEVICES)
def test_magnitude(device):
    x = rand((3, 5, 7)).to(device)
    close(ops.magnitude(x), x.abs())
    close(ops.magnitude(x.conj()), x.abs())
    with pytest.raises(TypeError, match="complex"):
        ops.magnitude(x.real)


@pytest.mark.parametrize("device", DEVICES)
def test_mask_covariance_and_subset_keep(device):
    keep = ops.coil_subset_keep(6, [4, 0, 1], device=device)
    want = torch.tensor([True, True, False, False, True, False], device=keep.device)
    assert keep.device.type == device and torch.equal(keep, want)
    cov = rand((6, 6)).to(device)
    close(ops.mask_covariance(cov, keep), cov * (keep[:, None] & keep[None, :]))
    with pytest.raises(ValueError, match="eval_keep"):
        ops.coil_subset_keep(3, [3], device=device)


@needs_cuda
def test_cuda_refuses_double_precision_by_name():
    x = rand((2, 3, 4, 4), torch.complex128).cuda()
    for call in (lambda: ops.rss(x, 1), lambda: ops.magnitude(x)):
        with pytest.raises(NotImplementedError, match="complex64"):
            call()


@needs_cuda
def test_cuda_entries_do_not_synchronise():
    img = rand((2, 8, 32, 32)).cuda()
    keep = ops.coil_subset_keep(8, [0, 2], device="cuda")
    cov = rand((8, 8)).cuda()
    ops.rss(img, 1), ops.magnitude(img)  # warm-up
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        ops.rss(img, 1)
        ops.magnitude(img)
        ops.mask_covariance(cov, keep)
    finally:
        torch.cuda.set_sync_debug_mode("default")
