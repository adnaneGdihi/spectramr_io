"""``spectramr_io.percentile`` on CUDA: bitwise the CPU entry (and so ``np.percentile``), a volume
past torch.quantile's 2^24-element limit, and no host sync."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
import spectramr_io
from spectramr_io import gpu, quantiles

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
PS = (0.0, 0.5, 1.0, 25.0, 50.0, 99.0, 99.5, 100.0)


def same(a, b):
    return torch.equal(a.isnan(), b.isnan()) and torch.equal(a.nan_to_num(), b.nan_to_num())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [1, 2, 3, 1000, 65537])
@pytest.mark.parametrize("kind", ["normal", "ties", "inf", "nan", "neg_nan"])
def test_cuda_percentile_is_the_cpu_entry_bitwise(dtype, n, kind):
    g = torch.Generator().manual_seed(n)
    x = torch.randn(n, generator=g, dtype=dtype) * 100 + 0.25
    if kind == "ties":
        x = x.round() + 0.5
    elif kind == "inf" and n > 2:
        x[n // 3] = float("inf")
    elif kind == "nan":
        x[-1] = float("nan")
    elif kind == "neg_nan":
        x[n // 2] = -float("nan")  # sorts to either end by its sign bit
    want = spectramr_io.percentile(x, PS)
    got = spectramr_io.percentile(x.cuda(), PS)
    assert got.is_cuda and got.dtype == torch.float64
    assert same(got.cpu(), want)


def test_a_volume_past_torch_quantiles_limit():
    x = torch.rand(260, 256, 256, dtype=torch.float32, generator=torch.Generator().manual_seed(1))
    want = np.percentile(x.numpy(), (0.5, 99.5))
    got = spectramr_io.percentile(x.cuda(), (0.5, 99.5)).cpu().numpy()
    assert np.array_equal(got, want)


def test_no_host_sync():
    x = torch.randn(4, 64, 64, device="cuda")
    prov: dict = {}
    spectramr_io.percentile(x, PS)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = spectramr_io.percentile(x, PS, provenance=prov)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert prov["backends"] == {quantiles.PERCENTILE: "cuda"}
    assert same(got.cpu(), spectramr_io.percentile(x.cpu(), PS))
