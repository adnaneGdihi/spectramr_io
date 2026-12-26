"""The dense total-variation pieces shared by the Krylov lane's composite tests."""

import numpy as np

N = 16


def differences():
    """The periodic forward differences, rows then columns, of a flattened ``(N, N)`` image."""
    step = np.roll(np.eye(N), 1, 1) - np.eye(N)
    return np.concatenate([np.kron(step, np.eye(N)), np.kron(np.eye(N), step)])


D = differences()


def length(u):
    return np.sqrt((np.abs(u.reshape(2, -1)) ** 2).sum(0))


def clip(u, lam):
    return (u.reshape(2, -1) / np.maximum(length(u) / lam, 1)).ravel()


def peak_of(a, y):
    return np.abs(a.conj().T @ y).max()
