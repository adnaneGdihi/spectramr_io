"""GRAPPA from its definition (SPEC D8), NumPy float64 only: the reference a solver is checked against.

Per sampling pattern ``p``: ``W_p = argmin ||A_p W - T||^2 + lam0 ||W||^2`` with
``lam0 = lam ||A_p^H A_p||_F / n_p``, solved by ``lstsq`` on the augmented system. ``A_p`` holds one
row per calibration window lying inside the calibration block, sources ordered offset-major
(row-major offsets) and coil-minor; ``T`` holds the window centres. Sampled points are copied
through, and samples outside the grid count as unsampled.
"""

from __future__ import annotations

import numpy as np


def calibration_columns(mask):
    """The run of fully sampled columns through ``W // 2`` of a line mask along W."""
    line = mask.astype(bool).all(axis=0)
    a = b = mask.shape[1] // 2
    while a > 0 and line[a - 1]:
        a -= 1
    while b < len(line) - 1 and line[b + 1]:
        b += 1
    return slice(a, b + 1)


def patterns(mask, window=(5, 5)):
    """``{pattern (wh, ww) bytes: [(i, j), ...]}`` over the unsampled points."""
    wh, ww = window
    padded = np.pad(mask.astype(bool), [(wh // 2, wh // 2), (ww // 2, ww // 2)])
    out = {}
    for i, j in np.argwhere(~mask.astype(bool)):
        out.setdefault(padded[i : i + wh, j : j + ww].tobytes(), []).append((i, j))
    return out


def calibration_windows(kspace, mask, window=(5, 5)):
    """``(n_cal, wh, ww, C)`` from the calibration block."""
    block = kspace.astype(np.complex128)[:, :, calibration_columns(mask)]
    view = np.lib.stride_tricks.sliding_window_view(block, window, axis=(1, 2))
    return view.transpose(1, 2, 3, 4, 0).reshape(-1, *window, len(kspace))


def lam0(A, lam):
    return lam * np.linalg.norm(A.conj().T @ A) / A.shape[1]


def fit(windows, pattern, lam=0.01):
    """``(A, T, W)`` for one boolean ``(wh, ww)`` pattern."""
    wh, ww = pattern.shape
    A = windows[:, pattern].reshape(len(windows), -1)
    T = windows[:, wh // 2, ww // 2]
    n = A.shape[1]
    lhs = np.concatenate([A, np.sqrt(lam0(A, lam)) * np.eye(n)])
    rhs = np.concatenate([T, np.zeros((n, T.shape[1]))])
    return A, T, np.linalg.lstsq(lhs, rhs, rcond=None)[0]


def normal_residual(A, T, W, lam=0.01):
    """``||(A^H A + lam0 I) W - A^H T|| / ||A^H T||``."""
    rhs = A.conj().T @ T
    lhs = A.conj().T @ (A @ W) + lam0(A, lam) * W
    return float(np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs))


def reconstruct(kspace, mask, window=(5, 5), lam=0.01):
    """``kspace`` ``(C, H, W)`` is read only where ``mask`` is set."""
    wh, ww = window
    y = kspace.astype(np.complex128) * mask.astype(bool)
    windows = calibration_windows(y, mask, window)
    padded = np.pad(y, [(0, 0), (wh // 2, wh // 2), (ww // 2, ww // 2)])
    out = y.copy()
    for key, points in patterns(mask, window).items():
        pattern = np.frombuffer(key, bool).reshape(window)
        if not pattern.any():
            continue
        weights = fit(windows, pattern, lam)[2]
        for i, j in points:
            sources = padded[:, i : i + wh, j : j + ww].transpose(1, 2, 0)[pattern].ravel()
            out[:, i, j] = sources @ weights
    return out
