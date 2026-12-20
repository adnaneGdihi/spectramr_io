"""``spectramr_io.eigh`` on CPU against ``torch.linalg.eigh``, its phase convention, its refusals,
and that the production wheel carries it.

Tolerances (relative to ``max|w|`` of the matrix, or absolute on unit vectors): eigenvalues and
the reconstruction ``V diag(w) V^H`` 1e-12 for complex128 and ``C64`` for complex64 (the CPU entry
computes in float64 either way, so complex64 differs from torch's float32 LAPACK by torch's own
error); per-eigenvector projector ``|v_j^H u_j|`` within the same bound of 1 on matrices with
separated eigenvalues (an eigenvector is defined up to phase only).
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("spectramr_io")
torch = pytest.importorskip("torch")
import spectramr_io
from _parity_scan import parity_only_names
from spectramr_io import coverage, hermitian

C64 = 2e-5
PY = Path(__file__).resolve().parent.parent / "crates" / "spectramr_io" / "src" / "py"


def gram(lead, n, dtype, seed=0):
    """Hermitian positive semi-definite ``x x^H / k`` with separated eigenvalues in general."""
    g = torch.Generator().manual_seed(seed)
    k = 3 * n
    re = torch.randn(*lead, n, k, generator=g, dtype=torch.float64)
    im = torch.randn(*lead, n, k, generator=g, dtype=torch.float64)
    x = torch.complex(re, im)
    return (x @ x.mH / k).to(dtype)


def tol(dtype):
    return 1e-12 if dtype == torch.complex128 else C64


def check_against_torch(a, w, v):
    a128 = a.to(torch.complex128)
    w0, v0 = torch.linalg.eigh(a128)
    scale = w0.abs().amax(-1, keepdim=True).clamp_min(1e-300)
    t = tol(a.dtype)
    assert ((w.double() - w0).abs() / scale).max() <= t
    rec = (v.to(torch.complex128) * w.double().unsqueeze(-2)) @ v.to(torch.complex128).mH
    assert ((rec - a128).abs().amax((-2, -1)) / scale.squeeze(-1)).max() <= 4 * t
    eye = torch.eye(a.shape[-1], dtype=torch.complex128)
    assert (v.to(torch.complex128).mH @ v.to(torch.complex128) - eye).abs().max() <= 4 * t
    overlap = (v0.conj() * v.to(torch.complex128)).sum(-2).abs()
    assert (overlap - 1).abs().max() <= 50 * t


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("lead,n", [((5,), 1), ((7,), 2), ((3,), 3), ((2, 3), 4), ((4,), 8),
                                    ((3,), 17), ((2,), 32), ((1,), 40)])  # fmt: skip
def test_eigh_matches_torch_on_eigenvalues_and_eigenspaces(dtype, lead, n):
    a = gram(lead, n, dtype)
    w, v = spectramr_io.eigh(a)
    assert w.shape == (*lead, n) and v.shape == (*lead, n, n)
    assert v.dtype == dtype and w.dtype == (
        torch.float64 if dtype == torch.complex128 else torch.float32
    )
    assert torch.all(w[..., 1:] >= w[..., :-1])
    check_against_torch(a, w, v)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_the_largest_component_of_every_eigenvector_is_real_and_positive(dtype):
    _, v = spectramr_io.eigh(gram((6,), 9, dtype, seed=3))
    mag = v.abs()
    ref = mag.argmax(dim=-2, keepdim=True)
    z = v.gather(-2, ref)
    assert torch.all(z.imag == 0) and torch.all(z.real > 0)


def test_fix_phase_takes_the_first_of_equal_magnitudes():
    v = torch.tensor([[[1j, 0], [-1, 1]]], dtype=torch.complex128) / 2**0.5
    out = hermitian.fix_phase(v)
    # Column 0 ties |1j| with |-1|: row 0 (the first) is made real and positive.
    assert out[0, 0, 0].imag == 0 and out[0, 0, 0].real > 0
    assert torch.isclose(out[0, 1, 0], torch.tensor(1j * 2**-0.5, dtype=torch.complex128))
    assert out[0, 1, 1].imag == 0 and out[0, 1, 1].real > 0 and out[0, 0, 1] == 0


def test_only_the_lower_triangle_is_read():
    a = gram((4,), 6, torch.complex128, seed=5)
    junk = a.clone()
    iu = torch.triu_indices(6, 6, offset=1)
    junk[:, iu[0], iu[1]] = 7.0 - 3.0j
    junk.diagonal(dim1=-2, dim2=-1).imag.fill_(9.0)
    w, v = spectramr_io.eigh(junk)
    w0, v0 = spectramr_io.eigh(a)
    assert torch.equal(w, w0) and torch.equal(v, v0)


def test_repeated_eigenvalues_keep_index_order_and_the_identity_is_its_own_basis():
    w, v = spectramr_io.eigh(torch.eye(5, dtype=torch.complex128).expand(2, 5, 5))
    assert torch.equal(w, torch.ones(2, 5, dtype=torch.float64))
    assert torch.equal(v, torch.eye(5, dtype=torch.complex128).expand(2, 5, 5))


def test_refusals():
    a = gram((2,), 3, torch.complex64)
    with pytest.raises(TypeError, match="complex64 or complex128"):
        spectramr_io.eigh(a.real)
    with pytest.raises(ValueError, match=r"\(\.\.\., n, n\)"):
        spectramr_io.eigh(a[..., :2])
    with pytest.raises(ValueError, match="requires grad"):
        spectramr_io.eigh(a.clone().requires_grad_())
    bad = a.clone()
    bad[1, 2, 0] = float("nan")
    with pytest.raises(ValueError):
        spectramr_io.eigh(bad)


def test_eigh_is_a_tensor_op_with_both_backends_and_ships_in_the_production_wheel():
    assert coverage.TENSOR_OPS[hermitian.EIGH] == {
        "cpu": hermitian.eigh_cpu,
        "cuda": hermitian.eigh_cuda,
    }
    parity = parity_only_names(PY)
    assert not parity & {"eigh_into", "gpu_eigh", "percentile_numpy", "percentile_plan"}
    assert {"quantile_torch", "coil_gram_into", "linalg_inv_batch"} <= parity
    prov: dict = {}
    spectramr_io.eigh(gram((1,), 2, torch.complex64), provenance=prov)
    assert prov["backends"] == {hermitian.EIGH: "cpu"}
