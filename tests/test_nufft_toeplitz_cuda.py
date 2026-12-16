"""The Toeplitz normal operator on CUDA (`--features cuda` wheel) against the host kernel and the
owners' ``torchkbnufft``; runs on a GPU node (V100, P100) and skips elsewhere."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

nat = pytest.importorskip("spectramr_io")
if not hasattr(nat, "nufft2d_cuda_toeplitz_apply"):
    pytest.skip("the extension was built without --features cuda", allow_module_level=True)
from spectramr_io import gpu, toeplitz_entries  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

ULP_RTOL = 2e-5  # of the peak: float32 rounding of the adjoint and the reordered DFTs
OWNER_RTOL = 1e-4  # of the peak, as the host's parity with ToepNufft


def _radial(spokes: int, n: int, m: int) -> torch.Tensor:
    ang = np.arange(spokes) * math.pi * (3 - math.sqrt(5))
    r = (np.arange(n) - n / 2) / (n / 2) * math.pi
    k = np.stack([np.outer(np.cos(ang), r).ravel(), np.outer(np.sin(ang), r).ravel()])
    return torch.from_numpy(np.ascontiguousarray(k[:, :m].astype(np.float32)))


def _images(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g))


def _rel(got: torch.Tensor, want: torch.Tensor) -> float:
    a, b = got.cpu().to(torch.complex128), want.cpu().to(torch.complex128)
    return float((a - b).abs().max() / b.abs().max())


@pytest.fixture(scope="module")
def dev() -> torch.device:
    gpu.init()
    return torch.device("cuda", torch.cuda.current_device())


SIZES = [(24, 20, True), (17, 13, False), (64, 48, True)]


@pytest.mark.parametrize(("h", "w", "weighted"), SIZES)
def test_the_device_kernel_matches_the_host_kernel(dev, h, w, weighted) -> None:
    k = _radial(64, max(h, w), 3000)
    wt = torch.rand(k.shape[1], generator=torch.Generator().manual_seed(1)) + 0.1
    host = nat.toeplitz_kernel(k, (h, w), wt if weighted else None)
    got = nat.toeplitz_kernel(k.to(dev), (h, w), wt.to(dev) if weighted else None)
    assert got.device == dev and got.shape == host.shape and got.dtype == torch.complex64
    e = _rel(got, host)
    print(f"TOEP_CUDA kernel {h}x{w} weighted={weighted} rel_peak={e:.2e}")
    assert e < ULP_RTOL


@pytest.mark.parametrize(("h", "w", "weighted"), SIZES)
def test_the_device_apply_matches_the_host_apply(dev, h, w, weighted) -> None:
    k = _radial(64, max(h, w), 3000)
    wt = torch.rand(k.shape[1], generator=torch.Generator().manual_seed(2)) + 0.1
    khat = nat.toeplitz_kernel(k, (h, w), wt if weighted else None)
    x = _images((2, 3, h, w), 4)
    host = nat.toeplitz_apply(khat, x)
    got = nat.toeplitz_apply(khat.to(dev), x.to(dev))
    assert got.device == dev and got.shape == x.shape
    e = _rel(got, host)
    print(f"TOEP_CUDA apply {h}x{w} weighted={weighted} rel_peak={e:.2e}")
    assert e < ULP_RTOL


@pytest.mark.parametrize(("h", "w"), [(24, 20), (32, 32)])
def test_the_device_operator_matches_the_owners(dev, h, w) -> None:
    tkbn = pytest.importorskip("torchkbnufft")
    k = _radial(48, max(h, w), 2000).to(dev)
    wt = (torch.rand(1, k.shape[1], generator=torch.Generator().manual_seed(0)) + 0.1).to(dev)
    theirs = tkbn.calc_toeplitz_kernel(k, im_size=(h, w), weights=wt)
    ours = nat.toeplitz_kernel(k, (h, w), wt)
    assert _rel(ours * (4 * h * w), theirs) < OWNER_RTOL
    x = _images((2, 3, h, w), 5).to(dev)
    want = tkbn.ToepNufft()(x, theirs)
    assert _rel(nat.toeplitz_apply(ours, x), want) < OWNER_RTOL


def test_repeated_device_calls_are_bitwise_equal(dev) -> None:
    k = _radial(64, 40, 3000).to(dev)
    a, b = nat.toeplitz_kernel(k, (40, 36)), nat.toeplitz_kernel(k, (40, 36))
    assert torch.equal(a, b)
    x = _images((5, 40, 36), 6).to(dev)
    assert torch.equal(nat.toeplitz_apply(a, x), nat.toeplitz_apply(a, x))


def test_the_device_apply_never_syncs_the_host(dev) -> None:
    khat = nat.toeplitz_kernel(_radial(32, 32, 1000).to(dev), (32, 32))
    x = _images((2, 2, 32, 32), 7).to(dev)
    nat.toeplitz_apply(khat, x)  # plans cuFFT for this batch
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        nat.toeplitz_apply(khat, x)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_the_device_refusals(dev) -> None:
    k = _radial(16, 16, 400)
    bad = k.clone()
    bad[1, 3] = float("nan")
    with pytest.raises(ValueError, match="non-finite or outside"):
        nat.toeplitz_kernel(bad.to(dev), (16, 16))
    khat = nat.toeplitz_kernel(k.to(dev), (16, 16))
    x = _images((1, 16, 16), 1)
    with pytest.raises(ValueError, match="mixes devices"):
        nat.toeplitz_apply(khat, x)
    with pytest.raises(ValueError, match="requires grad"):
        nat.toeplitz_apply(khat, x.to(dev).requires_grad_(True))
    prov: dict = {}
    nat.toeplitz_apply(khat, x.to(dev), provenance=prov)
    assert prov["backends"] == {toeplitz_entries.APPLY: "cuda"}
    assert nat.toeplitz_apply(khat, x.to(dev)[:0]).shape == (0, 16, 16)
