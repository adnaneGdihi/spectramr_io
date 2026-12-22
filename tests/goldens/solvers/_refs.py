"""Reference-side operators for ``make_goldens.py``: NumPy/SciPy, sigpy and pywt; no spectramr code.

Convention: centred orthonormal DFT on the last two axes, ``A = M F S`` with k-space ``(.., C, H, W)``,
maps ``(C, H, W)``, images ``(.., H, W)``, data term ``1/2 ||Ax - y||^2``, float64 throughout.
"""

from __future__ import annotations

import numpy as np
import pywt
import scipy.fft as sfft
import sigpy as sp
from scipy.sparse.linalg import LinearOperator

AXES = (-2, -1)


def fft2c(x):
    return sfft.fftshift(sfft.fft2(sfft.ifftshift(x, axes=AXES), norm="ortho"), axes=AXES)


def ifft2c(k):
    return sfft.fftshift(sfft.ifft2(sfft.ifftshift(k, axes=AXES), norm="ortho"), axes=AXES)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


class Sense:
    """``mask`` is ``(H, W)`` or ``(E, H, W)``; ``x`` then carries the same leading ``E``."""

    def __init__(self, maps, mask, y):
        self.S = maps.astype(np.complex128)
        self.M = mask.astype(np.float64)[..., None, :, :]
        self.y = self.M * y.astype(np.complex128)
        self.b = self.adj(self.y)
        self.L = float((np.abs(self.S) ** 2).sum(0).max())
        self.s = float(np.abs(self.b).max())

    def fwd(self, x):
        return self.M * fft2c(self.S * x[..., None, :, :])

    def adj(self, k):
        return (np.conj(self.S) * ifft2c(self.M * k)).sum(-3)

    def normal(self, x):
        return self.adj(self.fwd(x))

    def data(self, x):
        return 0.5 * float(np.linalg.norm(self.fwd(x) - self.y) ** 2)

    def linear_operator(self):
        n, m = self.b.size, self.y.size
        return LinearOperator(
            (m, n),
            matvec=lambda v: self.fwd(v.reshape(self.b.shape)).ravel(),
            rmatvec=lambda v: self.adj(v.reshape(self.y.shape)).ravel(),
            dtype=np.complex128,
        )


class Wavelet:
    """pywt ``mode="periodization"``, image-shaped layout; ``detail`` excludes the coarsest block."""

    def __init__(self, name, levels=3):
        self.name, self.levels = name, levels

    def _dwt(self, a, axis):
        return np.concatenate(pywt.dwt(a, self.name, mode="periodization", axis=axis), axis=axis)

    def _idwt(self, c, axis):
        low, high = np.split(c, 2, axis=axis)
        return pywt.idwt(low, high, self.name, mode="periodization", axis=axis)

    def fwd(self, x):
        out = np.array(x, copy=True)
        for level in range(self.levels):
            h, w = x.shape[-2] >> level, x.shape[-1] >> level
            out[..., :h, :w] = self._dwt(self._dwt(out[..., :h, :w], -2), -1)
        return out

    def inv(self, c):
        out = np.array(c, copy=True)
        for level in reversed(range(self.levels)):
            h, w = c.shape[-2] >> level, c.shape[-1] >> level
            out[..., :h, :w] = self._idwt(self._idwt(out[..., :h, :w], -1), -2)
        return out

    def detail(self, shape):
        m = np.ones(shape[-2:], bool)
        m[: shape[-2] >> self.levels, : shape[-1] >> self.levels] = False
        return m

    def prox(self, x, t):
        c = self.fwd(x)
        return self.inv(np.where(self.detail(x.shape), sp.soft_thresh(t, c), c))

    def group_prox(self, x, t):
        """Joint sparsity over axis 0 (E) of the detail coefficients."""
        c = self.fwd(x)
        mag = np.linalg.norm(c, axis=0, keepdims=True)
        shrunk = c * np.maximum(0.0, 1.0 - t / np.maximum(mag, 1e-300))
        return self.inv(np.where(self.detail(x.shape), shrunk, c))

    def value(self, x):
        return float(np.abs(self.fwd(x))[..., self.detail(x.shape)].sum())

    def group_value(self, x):
        return float(np.linalg.norm(self.fwd(x), axis=0)[self.detail(x.shape)].sum())


def _blocks(x, b):
    """``(E, H, W)`` to ``(n_blocks, b*b, E)`` for a tiling from index 0 (``b`` divides H and W)."""
    e, h, w = x.shape
    return x.reshape(e, h // b, b, w // b, b).transpose(1, 3, 2, 4, 0).reshape(-1, b * b, e)


def _unblocks(t, shape, b):
    e, h, w = shape
    return t.reshape(h // b, w // b, b, b, e).transpose(4, 0, 2, 1, 3).reshape(shape)


def casorati(x, block):
    return x.reshape(x.shape[0], -1).T[None] if block is None else _blocks(x, block)


def svt(x, t, block=None):
    u, s, vh = np.linalg.svd(casorati(x, block), full_matrices=False)
    z = (u * np.maximum(s - t, 0.0)[..., None, :]) @ vh
    return z[0].T.reshape(x.shape) if block is None else _unblocks(z, x.shape, block)


def nuclear(x, block=None):
    return float(np.linalg.svd(casorati(x, block), compute_uv=False).sum())


def fista(A, prox, lam, iters, x0=None):
    """``sigpy.alg.GradientMethod(accelerate=True)`` on the operators above; starts at ``A^H y``."""
    x = (A.b if x0 is None else x0).copy()
    alg = sp.alg.GradientMethod(
        lambda v: A.normal(v) - A.b,
        x,
        1.0 / A.L,
        proxg=lambda a, v: prox(v, a * lam),
        max_iter=iters,
        accelerate=True,
    )
    while not alg.done():
        alg.update()
    return alg.x


def fista_loop(A, prox, lam, iters):
    """SPEC F.5 written out: the second route for ``fista``."""
    x = z = A.b.copy()
    t, step = 1.0, 1.0 / A.L
    for _ in range(iters):
        new = prox(z - step * (A.normal(z) - A.b), step * lam)
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        z = new + (t - 1.0) / t_new * (new - x)
        x, t = new, t_new
    return x


def grad(x):
    """SPEC 4.2: periodic forward differences over the last two axes, stacked in front.

    ``sigpy.linop.FiniteDifference`` differences backward, which changes isotropic TV.
    """
    return np.stack([np.roll(x, -1, a) - x for a in AXES])


def grad_adj(p):
    return sum(np.roll(part, 1, a) - part for part, a in zip(p, AXES, strict=True))


def prox_residual(A, prox, lam, x):
    """Norm of the gradient mapping at ``x`` over ``||A^H y||``; zero only at a minimiser."""
    a = 1.0 / A.L
    return float(
        np.linalg.norm(x - prox(x - a * (A.normal(x) - A.b), a * lam)) / a / np.linalg.norm(A.b)
    )


def pdhg(A, iters, prox_x=None, G=None, adjoint_g=None, dual=None, norm_g=0.0, sigma=0.1):
    """``sigpy.alg.PrimalDualHybridGradient`` on ``1/2||Ax-y||^2 + g(x)`` or ``+ h(G x)``."""
    m = A.y.size
    shape_x, shape_y = A.b.shape, A.y.shape
    v_shape = G(np.zeros(shape_x, np.complex128)).shape if G else (0,)

    def K(x):
        parts = [A.fwd(x).ravel()]
        return np.concatenate(parts + ([G(x).ravel()] if G else []))

    def KH(u):
        x = A.adj(u[:m].reshape(shape_y))
        return x + adjoint_g(u[m:].reshape(v_shape)) if G else x

    def proxfc(s, u):
        out = u.copy()
        out[:m] = (u[:m] - s * A.y.ravel()) / (1.0 + s)
        if G:
            out[m:] = dual(u[m:].reshape(v_shape)).ravel()
        return out

    tau = 0.99 / (sigma * (A.L + norm_g))
    alg = sp.alg.PrimalDualHybridGradient(
        proxfc,
        (lambda t, v: prox_x(v, t)) if prox_x else (lambda t, v: v),
        K,
        KH,
        np.zeros(shape_x, np.complex128),
        np.zeros(m + int(np.prod(v_shape)), np.complex128),
        tau,
        sigma,
        max_iter=iters,
    )
    while not alg.done():
        alg.update()
    return alg.x


def admm_tv(A, lam, G, adjoint_g, shrink, iters, rho, cg_iter=5):
    """Scaled-dual ADMM on ``z = G x`` with warm-started CG, ``rho`` relative to ``L``."""
    rho = rho * A.L
    x = np.zeros_like(A.b)
    z = G(x)
    u = np.zeros_like(z)

    def Q(t):
        return A.normal(t) + rho * adjoint_g(G(t))

    for _ in range(iters):
        r = A.b + rho * adjoint_g(z - u) - Q(x)
        p = r.copy()
        rr = np.vdot(r, r).real
        for _ in range(cg_iter):
            if rr == 0:
                break
            q = Q(p)
            a = rr / np.vdot(p, q).real
            x, r = x + a * p, r - a * q
            rr, old = np.vdot(r, r).real, rr
            p = r + (rr / old) * p
        d = G(x)
        z = shrink(d + u, lam / rho)
        u = u + d - z
    return x
