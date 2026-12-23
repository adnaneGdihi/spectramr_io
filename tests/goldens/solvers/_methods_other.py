"""Subspace and the dense non-Cartesian golden."""

from __future__ import annotations

import numpy as np
import sigpy as sp
from _checks import damped_lsqr, require
from _inputs import ndft
from _refs import Sense, rel
from scipy.sparse.linalg import LinearOperator


def subspace(d, book):
    A = Sense(d["stack_maps"], d["stack_mask"], d["stack_kspace"])
    phi = d["stack_basis"].astype(np.complex128)
    expand = lambda a: np.einsum("ek,khw->ehw", phi, a)  # noqa: E731
    reduce = lambda x: np.einsum("ek,ehw->khw", np.conj(phi), x)  # noqa: E731
    b = reduce(A.b)
    mu = 0.01 * A.L
    x = np.zeros_like(b)
    alg = sp.alg.ConjugateGradient(
        lambda a: reduce(A.normal(expand(a))) + mu * a, b.copy(), x, max_iter=500, tol=0
    )
    while not alg.done():
        alg.update()
    op = A.linear_operator()
    composed = LinearOperator(
        (op.shape[0], b.size),
        matvec=lambda a: op.matvec(expand(a.reshape(b.shape)).ravel()),
        rmatvec=lambda k: reduce(op.rmatvec(k).reshape(A.b.shape)).ravel(),
        dtype=np.complex128,
    )
    other = damped_lsqr(composed, A.y, mu)
    err = rel(other.reshape(b.shape), x)
    require(err < 1e-7, f"subspace {err}")
    book.add(
        "subspace_cg_stack",
        array=x,
        reference="sigpy.alg.ConjugateGradient on Phi^H A^H A Phi",
        tolerance={"rel_l2": 2e-5},
        mask="stack",
        params={"mu_rel": 0.01, "mu_abs": mu, "L": A.L, "output": "coefficient images (K, H, W)"},
        checks={"scipy_lsqr": err},
    )


def nufft(d, book):
    maps = d["nufft_maps"].astype(np.complex128)
    shape = maps.shape[-2:]
    E = ndft(d["nufft_traj"], shape)
    M = np.concatenate([E * s.ravel()[None] for s in maps])
    y = d["nufft_samples"].astype(np.complex128).ravel()
    top = float(np.linalg.svd(M, compute_uv=False)[0] ** 2)
    mu = 0.01 * top
    n = M.shape[1]
    x = np.linalg.lstsq(
        np.concatenate([M, np.sqrt(mu) * np.eye(n)]), np.concatenate([y, np.zeros(n)]), rcond=None
    )[0]
    res = rel(M.conj().T @ (M @ x) + mu * x, M.conj().T @ y)
    require(res < 1e-10, f"nufft {res}")
    book.add(
        "cg_sense_nufft_dense",
        array=x.reshape(shape),
        reference="dense exact NDFT, numpy.linalg.lstsq",
        tolerance={"rel_l2": 1e-4},
        params={"mu_abs": mu, "norm_sq": top, "mu_note": "absolute; no density weights"},
        checks={"normal_equation_residual": res},
    )
