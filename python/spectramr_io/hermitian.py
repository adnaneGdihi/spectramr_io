"""Batched Hermitian eigendecomposition on the tensor's device: ``eigh(a) -> (w, v)``.

``eigh`` is the ``linalg:eigh`` row of ``coverage.TENSOR_OPS`` and runs through ``dispatch.op``:
the device picks the entry, a tensor that requires grad raises (the op is not differentiable;
``torch.linalg.eigh`` stays the owner under autograd), and nothing crosses between host and device.

Contract of ``torch.linalg.eigh(a)`` (``UPLO='L'``): ``a`` is ``(..., n, n)`` complex64 or
complex128, only its lower triangle is read and the diagonal's imaginary part is ignored; ``w`` is
``(..., n)`` real (float32 / float64) ascending, ``v`` ``(..., n, n)`` holds the eigenvectors as
columns, in ``a``'s dtype. Equal eigenvalues keep their index order.

Phase convention, identical on both devices: in every eigenvector the component of largest
magnitude (the first on ties) is real and positive. An eigenvector is defined only up to that
phase, and within a repeated eigenvalue only its eigenspace is defined, so two backends agree on
``w`` and on the projectors ``v v^H`` per eigenspace; their columns can differ by a phase where two
components are near-equal in magnitude.

CPU: the native ``eigh_into`` (Householder tridiagonalisation and implicit QL, float64; complex64
is widened and the outputs narrowed); a non-finite entry raises. CUDA, on the caller's stream with
no host synchronisation: ``n <= 32`` the native batched Jacobi kernel, float32 for complex64 and
float64 for complex128; ``n > 32`` the block-per-matrix Householder/QL kernel, complex64 computed
in float64, with a device workspace for at most 1024 matrices (``2 n^2 + 7 n + 8`` complex128 words
each). A matrix with a non-finite entry yields NaN ``w`` and ``v`` (a raise would need a sync).
complex128 with ``n > 32`` raises on CUDA.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

from spectramr_io import _native
from spectramr_io.dispatch import resolved

EIGH = "linalg:eigh"
CUDA_MAX_N = 32  # the Jacobi kernel; above it complex64 only


def eigh(a: Any, *, provenance: MutableMapping[str, Any] | None = None) -> tuple[Any, Any]:
    """``torch.linalg.eigh(a)`` as ``(w, v)`` on ``a``'s device; see the module for the contract."""
    import torch

    from spectramr_io import dispatch

    if not isinstance(a, torch.Tensor):
        raise TypeError(f"{EIGH}: expected a tensor, got {type(a).__name__}")
    if a.dim() < 2 or a.shape[-1] != a.shape[-2]:
        raise ValueError(f"{EIGH}: a must be (..., n, n), got shape {tuple(a.shape)}")
    if a.dtype not in (torch.complex64, torch.complex128):
        raise TypeError(f"{EIGH}: a must be complex64 or complex128, got {a.dtype}")
    lead, n = tuple(a.shape[:-2]), a.shape[-1]
    w, v = dispatch.op(EIGH, a.reshape(-1, n, n), provenance=provenance)
    return w.reshape(*lead, n), v.reshape(*lead, n, n)


def fix_phase(v: Any) -> Any:
    """``v`` (``(B, n, n)``, eigenvectors as columns) with each column's largest-magnitude component
    (the first on ties) made real and positive: the convention of the CUDA kernel."""
    import torch

    mag = v.real.square() + v.imag.square()
    ref = mag.argmax(dim=-2, keepdim=True)
    z = v.gather(-2, ref)
    mz = mag.gather(-2, ref).sqrt()
    out = v * torch.where(mz > 0, z.conj() / mz, torch.ones_like(z))
    return out.scatter(-2, ref, mz.to(v.dtype))


def eigh_cpu(a: Any, *, threads: int | None = None) -> tuple[Any, Any]:
    import torch

    wide = a.dtype == torch.complex128
    a128 = resolved(a.to(torch.complex128).contiguous())
    w = torch.empty(a128.shape[:-1], dtype=torch.float64)
    v = torch.empty_like(a128)
    _native.eigh_into(a128.numpy(), w.numpy(), v.numpy(), threads=threads)
    v = fix_phase(v)
    return (w, v) if wide else (w.float(), v.to(torch.complex64))


def eigh_cuda(a: Any, *, frame: tuple[int, int]) -> tuple[Any, Any]:
    import torch

    from spectramr_io import gpu

    n = a.shape[-1]
    wide = a.dtype == torch.complex128
    if n > CUDA_MAX_N and wide:
        raise NotImplementedError(
            f"{EIGH}: the CUDA kernels take complex128 for n <= {CUDA_MAX_N}, got n = {n}; move "
            "the batch to the CPU explicitly (a CUDA tensor never falls back to the host)"
        )
    gpu.init()
    a = resolved(a.contiguous())
    w = torch.empty(a.shape[:-1], dtype=torch.float64 if wide else torch.float32, device=a.device)
    v = torch.empty_like(a)
    scratch = 0
    if n > CUDA_MAX_N:
        size = _native.gpu_eigh_scratch_bytes(a.shape[0], n)
        work = torch.empty(size, dtype=torch.uint8, device=a.device)
        scratch = work.data_ptr()
    _native.gpu_eigh(*frame, a.data_ptr(), w.data_ptr(), v.data_ptr(), a.shape[0], n, wide, scratch)
    return w, v
