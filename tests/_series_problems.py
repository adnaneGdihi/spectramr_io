"""Explicit matrices and a float64 ADMM for the series methods' tests, apart from the library."""

import numpy as np


def difference(n, cyclic=False):
    """``x[i + 1] - x[i]``, the last row 0 or around to the first."""
    d = np.roll(np.eye(n), 1, axis=1) - np.eye(n)
    if not cyclic:
        d[-1] = 0
    return d


def _blocks(frames):
    rows = [f.shape[0] for f in frames]
    n = frames[0].shape[1]
    a = np.zeros((sum(rows), n * len(frames)), np.complex128)
    at = 0
    for e, f in enumerate(frames):
        a[at : at + len(f), e * n : (e + 1) * n] = f
        at += len(f)
    return a


def _centred(n, k):
    """``exp(-i k (j - n // 2))`` for every ``k``, ``j``."""
    return np.exp(-1j * np.outer(k, np.arange(n) - n // 2))


def radial_system(traj, maps):
    """``N S`` of a series, a trajectory ``(E, 2, M)`` in radians per voxel."""
    s = maps[0].numpy().astype(np.complex128)
    h, w = s.shape[-2:]
    out = []
    for t in traj.double().numpy():
        n = (_centred(h, t[0])[:, :, None] * _centred(w, t[1])[:, None, :]).reshape(-1, h * w)
        out.append(np.concatenate([n * c.ravel() for c in s]))
    return _blocks(out)


def cartesian_system(mask, maps):
    """``M F S`` of a series, a mask ``(E, H, W)``."""
    s = maps[0].numpy().astype(np.complex128)
    h, w = s.shape[-2:]
    f = [_centred(n, 2 * np.pi * (np.arange(n) - n // 2) / n) / np.sqrt(n) for n in (h, w)]
    f = np.kron(*f)
    return _blocks(
        [np.concatenate([m.ravel()[:, None] * f * c.ravel() for c in s]) for m in mask.numpy()]
    )


def soft(lam):
    """``lam ||.||_1``: its prox at step ``t`` and its value."""
    return (
        lambda z, t: z * np.maximum(1 - t * lam / np.maximum(np.abs(z), 1e-300), 0),
        lambda z: lam * np.abs(z).sum(),
    )


def clip_rows(lam, comps):
    """``lam`` times the sum of the lengths over ``comps`` stacked components."""

    def length(z):
        return np.sqrt((np.abs(z.reshape(comps, -1)) ** 2).sum(0))

    def prox(z, t):
        keep = np.maximum(1 - t * lam / np.maximum(length(z), 1e-300), 0)
        return (z.reshape(comps, -1) * keep).ravel()

    return prox, lambda z: lam * length(z).sum()


def svt(lam, frames):
    """``lam`` times the nuclear norm of the pixels by frames matrix."""

    def prox(z, t):
        u, s, v = np.linalg.svd(z.reshape(frames, -1), full_matrices=False)
        return ((u * np.maximum(s - t * lam, 0)) @ v).ravel()

    return prox, lambda z: lam * np.linalg.svd(z.reshape(frames, -1), compute_uv=False).sum()


def objective(a, y, terms, x):
    return 0.5 * np.linalg.norm(a @ x - y) ** 2 + sum(g(k @ x) for k, _, g in terms)


def admm(a, b, terms, iterations=4000):
    """``argmin 1/2 ||A x - y||^2 + sum g(K x)`` from ``b = A^H y``, ``terms`` of ``(K, prox, g)``."""
    gram = a.conj().T @ a
    rho = 0.1 * np.linalg.eigvalsh(gram)[-1]
    left = np.linalg.inv(gram + rho * sum(k.T @ k for k, _, _ in terms))
    z = [np.zeros(k.shape[0], np.complex128) for k, _, _ in terms]
    u = [v.copy() for v in z]
    for _ in range(iterations):
        x = left @ (
            b + rho * sum(k.T @ (v - w) for (k, _, _), v, w in zip(terms, z, u, strict=True))
        )
        for i, (k, prox, _) in enumerate(terms):
            z[i] = prox(k @ x + u[i], 1 / rho)
            u[i] += k @ x - z[i]
    return x
