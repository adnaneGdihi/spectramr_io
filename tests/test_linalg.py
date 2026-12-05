"""Coil linear algebra against its owners (``goldens/linalg_golden.npz``, ``gen_linalg_golden.py``).

Named tolerances (``max|a-b|`` over ``max|b|`` unless stated):
- eigh: eigenvalues ``1e-12`` of the largest; vectors ``1e-10`` after the owner's sign (LAPACK
  leaves component 0 real, so one sign per vector separates the two).
- ZCA: complex64 outputs within 2 ulp of float32 of ``max|W|``; condition ``1e-12`` relative.
- whitening and compression apply: ``COIL_SUM`` (a float32 sum over the coils, both sides).
- compression bases: the eigh basis after one sign per vector, the svd basis after one phase per
  vector, and the projector ``B B^H``, all ``BASIS`` (worst seen 2.4e-5); compressed energy per virtual coil ``1e-5``.
- covariance estimate (float64 owner): ``1e-14``.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")
Z = np.load(Path(__file__).parent / "goldens" / "linalg_golden.npz")
COIL_SUM = 1e-6
# The owner fits in complex64 (cheevd / cgesdd): a vector's error is about eps32 * l1 / gap.
BASIS = 5e-5


def interleave(z):
    """``(S, C, ...)`` complex -> ``(S, 2C, ...)`` real, ``0::2`` real and ``1::2`` imaginary."""
    return np.ascontiguousarray(
        np.stack([z.real, z.imag], axis=2).reshape(z.shape[0], -1, *z.shape[2:])
    )


def rel(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


@pytest.mark.parametrize("n", [1, 4, 16, 48])
def test_eigh_matches_lapack_up_to_a_sign_per_vector(n):
    a, w0, v0 = Z[f"eigh/{n}/a"], Z[f"eigh/{n}/w"], Z[f"eigh/{n}/v"]
    w, v = np.empty(w0.shape, w0.dtype), np.empty(v0.shape, v0.dtype)
    native.eigh_into(a, w, v, threads=2)
    assert np.abs(w - w0).max() <= 1e-12 * np.abs(w0).max()
    assert np.all(v[..., 0, :].imag == 0)
    assert np.abs(v0[..., 0, :].imag).max() == 0
    sign = np.sign(v[..., :1, :].real * v0[..., :1, :].real)
    assert rel(v * sign, v0) <= 1e-10


@pytest.mark.parametrize("name", ["committed", "scan"])
@pytest.mark.parametrize("kept", ["all", "sub"])
def test_zca_matches_the_whitening_basis(name, kept):
    key = f"zca/{name}/{kept}"
    cov, keep = Z[f"{key}/cov"], Z[f"{key}/keep"]
    w, u = np.empty_like(Z[f"{key}/whiten"]), np.empty_like(Z[f"{key}/unwhiten"])
    cond, n = native.zca_whitener_into(cov, w, u, keep=None if keep.all() else keep)
    assert n == keep.sum()
    for got, want in ((w, Z[f"{key}/whiten"]), (u, Z[f"{key}/unwhiten"])):
        assert np.abs(got - want).max() <= 2 * np.finfo(np.float32).eps * np.abs(want).max()
        assert np.array_equal(got == 0, want == 0)
    assert abs(cond / float(Z[f"{key}/condition"]) - 1) <= 1e-12


def test_zca_refuses_what_the_owner_refuses():
    cov = Z["zca/scan/all/cov"].copy()
    w, u = np.empty_like(cov), np.empty_like(cov)
    cov[0, 1] += 0.5
    with pytest.raises(ValueError, match="not Hermitian"):
        native.zca_whitener_into(cov, w, u)
    with pytest.raises(ValueError, match=r"positive definite|condition"):
        native.zca_whitener_into(np.zeros((3, 3), np.complex64), w[:3, :3].copy(), u[:3, :3].copy())
    with pytest.raises(ValueError, match="square"):
        native.zca_whitener_into(np.zeros((3, 2), np.complex64), w, u)


@pytest.mark.parametrize("layout", ["", "_pairs"])
def test_whitening_apply_is_the_owner_mix(layout):
    k = interleave(Z["whiten/k"]) if layout else Z["whiten/k"]
    want = Z[f"whiten/out{layout}"]
    out = np.empty_like(k)
    native.coil_mix_into(Z["whiten/w"], k, out, threads=3)
    assert rel(out, want) <= COIL_SUM
    again = np.empty_like(k)
    native.coil_mix_into(Z["whiten/w"], k, again, threads=1)
    assert np.array_equal(out, again)


def aligned(b, b0, solver):
    """``b`` rotated onto ``b0``: one sign (eigh) or one phase (svd) per vector."""
    ip = np.einsum("sck,sck->sk", b.conj(), b0)
    if solver == "eigh":
        return b * np.sign(ip.real)[:, None, :]
    return b * (ip / np.abs(ip))[:, None, :]


@pytest.mark.parametrize("solver", ["svd", "eigh"])
@pytest.mark.parametrize("lines", [None, 12])
def test_compression_matches_the_owner_up_to_phase(solver, lines):
    x = Z["compress/x"]
    key = f"compress/{solver}/{lines}"
    b0, y0 = Z[f"{key}/bases"], Z[f"{key}/out"]
    b = np.empty_like(b0)
    native.fit_coil_bases_into(x, b, 6, calibration_lines=lines, solver=solver, threads=2)
    if solver == "eigh":
        assert np.all(b[:, 0, :].imag == 0) and np.all(b0[:, 0, :].imag == 0)
    assert np.abs(aligned(b, b0, solver) - b0).max() <= BASIS
    proj = lambda m: np.einsum("sck,sdk->scd", m, m.conj())  # noqa: E731
    assert np.abs(proj(b) - proj(b0)).max() <= BASIS
    y = np.empty_like(y0)
    native.apply_coil_bases_into(x, b, y, threads=4)
    energy = lambda v: (np.abs(v) ** 2).sum(axis=(2, 3))  # noqa: E731
    assert np.abs(energy(y) / energy(y0) - 1).max() <= 1e-5
    ya = np.empty_like(y0)
    native.apply_coil_bases_into(x, aligned(b, b0, solver), ya)
    assert rel(ya, y0) <= BASIS
    for t in (1, 3):
        bt = np.empty_like(b0)
        native.fit_coil_bases_into(x, bt, 6, calibration_lines=lines, solver=solver, threads=t)
        assert np.array_equal(bt, b)


def test_compression_interleaved_layout_and_rank_deficient_data():
    xp, b0, y0 = interleave(Z["compress/x"]), Z["compress/pairs/bases"], Z["compress/pairs/out"]
    b = np.empty_like(b0)
    native.fit_coil_bases_into(xp, b, 6)
    bc = np.empty_like(b0)
    native.fit_coil_bases_into(Z["compress/x"], bc, 6)
    assert np.array_equal(b, bc)
    y = np.empty_like(y0)
    native.apply_coil_bases_into(xp, aligned(b, b0, "svd"), y)
    assert rel(y, y0) <= BASIS
    x, d0 = Z["compress/deficient/x"], Z["compress/deficient/bases"]
    d = np.empty_like(d0)
    native.fit_coil_bases_into(x, d, 4)
    gram = np.einsum("sck,scj->skj", d.conj(), d)
    assert np.abs(gram - np.eye(4)).max() <= 1e-6
    top = lambda m: np.einsum("sck,sdk->scd", m[..., :2], m[..., :2].conj())  # noqa: E731
    assert np.abs(top(d) - top(d0)).max() <= BASIS
    bad = Z["compress/x"].copy()
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        native.fit_coil_bases_into(bad, np.empty_like(b0), 6)
    with pytest.raises(ValueError, match="exceeds"):
        native.fit_coil_bases_into(Z["compress/x"], np.empty((2, 16, 17), np.complex64), 17)


def test_covariance_estimate_is_the_owners_pooled_masked_gram():
    x, mask, want = Z["cov/x"], Z["cov/mask"], Z["cov/out"]
    pre, c = x.shape[:2]
    out = np.empty((c, c), np.complex128)
    n = native.coil_gram_into(x, out, mask=mask.reshape(-1).astype(np.uint8), pooled=True)
    assert n == pre * mask.sum()
    assert rel(out, want) <= 1e-14


def test_outputs_may_not_alias_and_calls_release_the_gil():
    x = Z["compress/x"]
    with pytest.raises(ValueError, match="overlap"):
        native.apply_coil_bases_into(x, np.zeros((2, 16, 16), np.complex64), x)
    big = (np.random.default_rng(1).standard_normal((2, 16, 384, 384)) * 1j).astype(np.complex64)
    out, ticks, done = np.empty((2, 16, 384, 384), np.complex64), [], threading.Event()

    def tick():
        while not done.is_set():
            ticks.append(1)

    t = threading.Thread(target=tick)
    t.start()
    native.coil_mix_into(np.eye(16, dtype=np.complex64), big, out, threads=1)
    done.set()
    t.join()
    assert len(ticks) > 10
