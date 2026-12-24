"""``spectramr_io.eigh`` on CUDA: the batched Jacobi kernel against the CPU entry and
``torch.linalg.eigh``, its phase convention, NaN for a non-finite matrix, and no host sync.

Bounds (relative to ``max|w|`` per matrix, absolute on unit vectors): complex64 ``F32`` (float32
Jacobi; the simulation of the kernel's arithmetic stayed below 1e-6 up to n = 32), complex128
``F64``. The CPU entry's eigenvectors follow the same phase convention, but a column can still
differ by a phase where two components are near-equal in magnitude, so vectors are compared by
``|v_j^H u_j|`` on matrices with separated eigenvalues.
"""

from __future__ import annotations

import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
import spectramr_io
from spectramr_io import gpu, hermitian

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and gpu.available()),
    reason="needs a CUDA device and a --features cuda wheel",
)
F32, F64 = 2e-5, 1e-12
NS = [1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32]


def gram(lead, n, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = 3 * n
    x = torch.complex(
        torch.randn(*lead, n, k, generator=g, dtype=torch.float64),
        torch.randn(*lead, n, k, generator=g, dtype=torch.float64),
    )
    return (x @ x.mH / k).to(dtype)


def close(a, w, v, bound):
    a128 = a.cpu().to(torch.complex128)
    w0, v0 = torch.linalg.eigh(a128)
    w, v = w.cpu().double(), v.cpu().to(torch.complex128)
    scale = w0.abs().amax(-1, keepdim=True).clamp_min(1e-300)
    assert ((w - w0).abs() / scale).max() <= bound
    rec = (v * w.unsqueeze(-2)) @ v.mH
    assert ((rec - a128).abs().amax((-2, -1)) / scale.squeeze(-1)).max() <= 10 * bound
    eye = torch.eye(a.shape[-1], dtype=torch.complex128)
    assert (v.mH @ v - eye).abs().max() <= 10 * bound
    assert ((v0.conj() * v).sum(-2).abs() - 1).abs().max() <= 100 * bound


@pytest.mark.parametrize("dtype,bound", [(torch.complex64, F32), (torch.complex128, F64)])
@pytest.mark.parametrize("n", NS)
def test_cuda_eigh_matches_lapack(dtype, bound, n):
    a = gram((3, 37), n, dtype, seed=n)
    w, v = spectramr_io.eigh(a.cuda())
    assert w.is_cuda and v.is_cuda and v.dtype == dtype and w.shape == (3, 37, n)
    assert w.dtype == (torch.float64 if dtype == torch.complex128 else torch.float32)
    assert torch.all(w[..., 1:] >= w[..., :-1])
    close(a, w, v, bound)
    wc, _ = spectramr_io.eigh(a)
    scale = wc.double().abs().amax(-1, keepdim=True)
    assert ((w.cpu().double() - wc.double()).abs() / scale).max() <= bound


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_cuda_eigh_agrees_with_torch_on_device(dtype):
    a = gram((256,), 8, dtype, seed=1).cuda()
    w, _ = spectramr_io.eigh(a)
    try:
        w0 = torch.linalg.eigh(a).eigenvalues
    except (torch.linalg.LinAlgError, torch.cuda.OutOfMemoryError) as e:
        pytest.skip(f"torch.linalg.eigh failed on this device: {e}")
    bound = F32 if dtype == torch.complex64 else F64
    assert ((w - w0).abs() / w0.abs().amax(-1, keepdim=True)).max().item() <= bound


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_phase_convention_and_lower_triangle(dtype):
    a = gram((50,), 6, dtype, seed=2)
    junk = a.clone()
    iu = torch.triu_indices(6, 6, offset=1)
    junk[:, iu[0], iu[1]] = 5.0 + 1.0j
    junk.diagonal(dim1=-2, dim2=-1).imag.fill_(3.0)
    w, v = spectramr_io.eigh(a.cuda())
    wj, vj = spectramr_io.eigh(junk.cuda())
    assert torch.equal(w, wj) and torch.equal(v, vj)
    ref = v.abs().argmax(dim=-2, keepdim=True)
    z = v.gather(-2, ref)
    assert torch.all(z.imag == 0).item() and torch.all(z.real > 0).item()


def test_identity_and_zero_matrices():
    eye = torch.eye(7, dtype=torch.complex64).expand(3, 7, 7).cuda()
    w, v = spectramr_io.eigh(eye)
    assert torch.equal(w.cpu(), torch.ones(3, 7)) and torch.equal(v, eye)
    w, v = spectramr_io.eigh(torch.zeros(2, 5, 5, dtype=torch.complex128).cuda())
    assert torch.equal(w.cpu(), torch.zeros(2, 5, dtype=torch.float64))
    assert torch.equal(v.cpu(), torch.eye(5, dtype=torch.complex128).expand(2, 5, 5))


def test_a_matrix_that_does_not_converge_gives_nan():
    from spectramr_io import _native, dispatch

    a = gram((3,), 8, torch.complex64, seed=5).cuda().contiguous()
    a[1] = torch.eye(8, dtype=torch.complex64, device="cuda")  # needs no rotation
    w, v = torch.zeros(3, 8, device="cuda"), torch.zeros_like(a)
    gpu.init()
    frame = dispatch.frame(a.device)
    ptr = (a.data_ptr(), w.data_ptr(), v.data_ptr())
    _native.gpu_eigh(*frame, *ptr, 3, 8, False, 0, max_sweeps=1)
    assert torch.isnan(w[[0, 2]]).all().item() and torch.isnan(v[[0, 2]].real).all().item()
    assert torch.isfinite(w[1]).all().item() and torch.isfinite(v[1].real).all().item()


def test_a_non_finite_matrix_gives_nan_and_leaves_the_others():
    a = gram((4,), 5, torch.complex64, seed=4)
    a[2, 3, 1] = float("inf")
    w, v = spectramr_io.eigh(a.cuda())
    assert torch.isnan(w[2]).all().item() and torch.isnan(v[2].real).all().item()
    keep = [0, 1, 3]
    close(a[keep], w[keep], v[keep], F32)


def test_grid_stride_past_the_block_cap():
    # n = 17 complex128 runs one matrix per block, so 65541 matrices take the grid-stride loop.
    a = gram((65536 + 5,), 17, torch.complex128, seed=6)
    w, v = spectramr_io.eigh(a.cuda())
    for idx in (slice(0, 5), slice(-5, None)):
        close(a[idx], w[idx], v[idx], F64)


def test_empty_batch():
    for n in (4, 48):
        w, v = spectramr_io.eigh(torch.zeros(0, n, n, dtype=torch.complex64).cuda())
        assert w.shape == (0, n) and v.shape == (0, n, n)


@pytest.mark.parametrize("n", [33, 144, 232])
def test_cuda_complex128_eigh_above_32_matches_lapack(n):
    a = gram((3,), n, torch.complex128, seed=n)
    a[1] = 0
    a[1, : n // 2, : n // 2] = torch.eye(n // 2, dtype=torch.complex128)  # repeated and zero
    w, v = spectramr_io.eigh(a.cuda())
    assert w.dtype == torch.float64 and v.dtype == torch.complex128
    close(a[[0, 2]], w[[0, 2]], v[[0, 2]], F64)
    rec = (v[1] * w[1].unsqueeze(-2)) @ v[1].mH
    assert (rec.cpu() - a[1]).abs().max() <= F64
    eye = torch.eye(n, dtype=torch.complex128, device="cuda")
    assert (v[1].mH @ v[1] - eye).abs().max() <= F64


@pytest.mark.parametrize("n", [33, 48, 64, 128])
def test_cuda_eigh_above_32_matches_lapack(n):
    a = gram((2, 5), n, torch.complex64, seed=n)
    junk = a.clone()
    iu = torch.triu_indices(n, n, offset=1)
    junk[..., iu[0], iu[1]] = 5.0 + 1.0j
    prov: dict = {}
    w, v = spectramr_io.eigh(junk.cuda(), provenance=prov)
    assert prov["backends"] == {hermitian.EIGH: "cuda"}
    assert w.is_cuda and v.dtype == torch.complex64 and w.dtype == torch.float32
    assert torch.all(w[..., 1:] >= w[..., :-1])
    # LAPACK is the reference: torch 2.14's own CUDA eigh is wrong on batched complex64 past n = 64,
    # and raises when the allocator hands it memory holding NaN.
    close(a, w, v, 1e-5)
    norm = torch.linalg.matrix_norm(a)
    av = a.cuda() @ v - v * w.unsqueeze(-2)
    assert (torch.linalg.matrix_norm(av).cpu() / norm).max() <= 1e-4
    z = v.gather(-2, v.abs().argmax(dim=-2, keepdim=True))
    assert torch.all(z.imag == 0).item() and torch.all(z.real > 0).item()


def test_cuda_eigh_above_32_runs_past_one_launch_without_a_sync():
    a = gram((1024 + 3,), 40, torch.complex64, seed=9)
    a[7, 2, 1] = float("nan")
    a = a.cuda()
    spectramr_io.eigh(a[:1])
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        w, v = spectramr_io.eigh(a)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.isnan(w[7]).all().item() and torch.isnan(v[7].real).all().item()
    for idx in (slice(0, 5), slice(-5, None)):
        close(a[idx].cpu(), w[idx], v[idx], 1e-5)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_no_host_sync(dtype):
    a = gram((1024,), 8, dtype).cuda()
    prov: dict = {}
    spectramr_io.eigh(a)  # warm-up: gpu.init and the module load may synchronise once
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        w, v = spectramr_io.eigh(a, provenance=prov)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert prov["backends"] == {hermitian.EIGH: "cuda"}
    close(a, w, v, F32 if dtype == torch.complex64 else F64)
