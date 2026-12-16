"""The Toeplitz normal operator on the host: the bindings, the dispatched op and its refusals,
and parity with the owners' ``torchkbnufft.calc_toeplitz_kernel`` / ``ToepNufft``."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

native = pytest.importorskip("spectramr_io")
from spectramr_io import coverage, toeplitz_entries  # noqa: E402

RTOL = 1e-4  # of the output's peak, the owners' ToepNufft against its own direct pair: 1.6e-5
# Of the peak: the owners' ToepNufft is 2.4e-4 from the exact A^H W A at 24x20 and 32x32, ours 4e-6.
OWNER_RTOL = 5e-4


def _radial(spokes: int, n: int, m: int) -> np.ndarray:
    ang = np.arange(spokes) * math.pi * (3 - math.sqrt(5))
    r = (np.arange(n) - n / 2) / (n / 2) * math.pi
    k = np.stack([np.outer(np.cos(ang), r).ravel(), np.outer(np.sin(ang), r).ravel()])
    return np.ascontiguousarray(k[:, :m].astype(np.float32))


def _images(shape: tuple[int, ...], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.complex128), b.astype(np.complex128)
    return float(np.abs(a64 - b64).max() / np.abs(b64).max())


def _direct(k: np.ndarray, x: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    y = np.empty((*x.shape[:-2], k.shape[1]), np.complex64)
    native.nufft2d_forward_into(k, x, y)
    out = np.empty_like(x)
    native.nufft2d_adjoint_into(k, y, out, weights=w)
    return out


@pytest.mark.parametrize(("h", "w", "weighted"), [(24, 20, True), (17, 13, False), (32, 32, True)])
def test_the_bound_operator_is_the_weighted_normal_operator(h, w, weighted) -> None:
    k = _radial(48, max(h, w), 1500)
    wt = np.random.default_rng(1).uniform(0.1, 1.0, k.shape[1]).astype(np.float32)
    khat = native.nufft2d_toeplitz_kernel(k, h, w, weights=wt if weighted else None)
    assert khat.shape == (2 * h, 2 * w) and khat.dtype == np.complex64
    x = _images((2, 3, h, w), 4)
    out = np.empty_like(x)
    native.nufft2d_toeplitz_apply_into(khat, x, out)
    assert _rel(out, _direct(k, x, wt if weighted else None)) < RTOL


def test_the_bindings_do_not_depend_on_the_thread_count() -> None:
    k = _radial(64, 48, 3000)
    one = native.nufft2d_toeplitz_kernel(k, 48, 40, threads=1)
    four = native.nufft2d_toeplitz_kernel(k, 48, 40, threads=4)
    assert one.tobytes() == four.tobytes()
    x = _images((5, 48, 40), 2)
    a, b = np.empty_like(x), np.empty_like(x)
    native.nufft2d_toeplitz_apply_into(one, x, a, threads=1)
    native.nufft2d_toeplitz_apply_into(one, x, b, threads=4)
    assert a.tobytes() == b.tobytes()


def test_the_bindings_refuse_mismatched_buffers() -> None:
    k = _radial(8, 8, 60)
    khat = native.nufft2d_toeplitz_kernel(k, 8, 6)
    x = _images((2, 8, 6), 0)
    with pytest.raises(ValueError, match="khat must be"):
        native.nufft2d_toeplitz_apply_into(khat[:-1], x, np.empty_like(x))
    with pytest.raises(ValueError, match="same shape"):
        native.nufft2d_toeplitz_apply_into(khat, x, np.empty((3, 8, 6), np.complex64))
    with pytest.raises((TypeError, ValueError), match=r"borrowed|overlap"):
        native.nufft2d_toeplitz_apply_into(khat, x, x)
    with pytest.raises(ValueError, match="traj must be"):
        native.nufft2d_toeplitz_kernel(k[:1].copy(), 8, 6)
    with pytest.raises(ValueError):
        native.nufft2d_toeplitz_kernel(k, 8, 6, weights=np.ones(3, np.float32))
    bad = k.copy()
    bad[0, 0] = 4.0
    with pytest.raises(ValueError):
        native.nufft2d_toeplitz_kernel(bad, 8, 6)


def test_the_op_rows_and_the_dispatched_host_path() -> None:
    for name in (toeplitz_entries.KERNEL, toeplitz_entries.APPLY):
        assert {"cpu", "cuda"} <= set(coverage.TENSOR_OPS[name])
    k = torch.from_numpy(_radial(32, 16, 800))
    wt = torch.rand(1, k.shape[1]) + 0.1
    prov: dict = {}
    khat = native.toeplitz_kernel(k, (16, 12), wt, provenance=prov)
    want = native.nufft2d_toeplitz_kernel(k.numpy(), 16, 12, weights=wt.reshape(-1).numpy())
    assert khat.numpy().tobytes() == want.tobytes()
    x = torch.from_numpy(_images((2, 2, 16, 12), 3))
    y = native.toeplitz_apply(khat, x, provenance=prov)
    ref = np.empty_like(x.numpy())
    native.nufft2d_toeplitz_apply_into(want, x.numpy(), ref)
    assert y.shape == x.shape and y.numpy().tobytes() == ref.tobytes()
    assert prov["backends"] == {toeplitz_entries.KERNEL: "cpu", toeplitz_entries.APPLY: "cpu"}


def test_the_op_refuses_grad_dtypes_and_shapes() -> None:
    k = torch.from_numpy(_radial(16, 8, 200))
    khat = native.toeplitz_kernel(k, (8, 8))
    x = torch.from_numpy(_images((1, 8, 8), 1))
    with pytest.raises(ValueError, match="requires grad"):
        native.toeplitz_apply(khat, x.clone().requires_grad_(True))
    with pytest.raises(ValueError, match="requires grad"):
        native.toeplitz_kernel(k.clone().requires_grad_(True), (8, 8))
    with pytest.raises(ValueError, match="float32"):
        native.toeplitz_kernel(k.double(), (8, 8))
    with pytest.raises(ValueError, match="complex64"):
        native.toeplitz_apply(khat, x.to(torch.complex128))
    with pytest.raises(ValueError, match="khat must be"):
        native.toeplitz_apply(khat, x[..., :7])
    with pytest.raises(ValueError, match=r"\(M,\) or \(1, M\)"):
        native.toeplitz_kernel(k, (8, 8), torch.ones(2, k.shape[1] // 2))


def test_the_cuda_entries_refuse_a_thread_count() -> None:
    # Checked before the device is touched, so it runs without a GPU.
    k = torch.from_numpy(_radial(16, 8, 200))
    khat = torch.zeros(16, 16, dtype=torch.complex64)
    x = torch.from_numpy(_images((1, 8, 8), 1))
    with pytest.raises(ValueError, match="threads is a host knob"):
        toeplitz_entries.kernel_cuda(k, size=(8, 8), frame=(0, 0), threads=2)
    with pytest.raises(ValueError, match="threads is a host knob"):
        toeplitz_entries.apply_cuda(khat, x, frame=(0, 0), threads=2)


@pytest.mark.parametrize(("h", "w"), [(24, 20), (32, 32)])
def test_parity_with_the_owners_toeplitz_kernel_and_apply(h, w) -> None:
    tkbn = pytest.importorskip("torchkbnufft")
    k = torch.from_numpy(_radial(48, max(h, w), 2000))
    wt = torch.rand(1, k.shape[1], generator=torch.Generator().manual_seed(0)) + 0.1
    theirs = tkbn.calc_toeplitz_kernel(k, im_size=(h, w), weights=wt)
    ours = native.toeplitz_kernel(k, (h, w), wt)
    assert theirs.shape == ours.shape
    assert _rel(ours.numpy(), theirs.numpy()) < OWNER_RTOL
    x = torch.from_numpy(_images((2, 3, h, w), 5))
    want = tkbn.ToepNufft()(x, theirs)
    assert _rel(native.toeplitz_apply(ours, x).numpy(), want.numpy()) < OWNER_RTOL


@pytest.mark.parametrize(("h", "w"), [(24, 20), (17, 13)])
def test_the_kernel_of_real_weights_is_real(h, w) -> None:
    # The lag -N cells have no +N partner; filled, they made khat non-Hermitian (imag 8e-3 of peak).
    k = _radial(48, max(h, w), 1500)
    wt = np.random.default_rng(3).uniform(0.1, 1.0, k.shape[1]).astype(np.float32)
    khat = native.nufft2d_toeplitz_kernel(k, h, w, weights=wt)
    assert np.abs(khat.imag).max() < 1e-5 * np.abs(khat).max()
    lags = np.abs(np.fft.ifft2(khat.astype(np.complex128)))
    assert max(lags[h].max(), lags[:, w].max()) < 1e-5 * lags.max()
