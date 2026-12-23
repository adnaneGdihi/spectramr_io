"""slice-GRAPPA written from its definition in float64 NumPy, and the collapse of real slices."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def shifted(k, shifts, axis=-1):
    """``k (S, C, h, w)`` with slice ``s`` moved by ``shifts[s]`` of the field of view towards
    increasing index: the Fourier shift theorem about the centred frequency."""
    n = k.shape[axis]
    m = np.arange(n) - n // 2
    ramp = np.exp(-2j * np.pi * np.asarray(shifts, np.float64)[:, None] * m)
    shape = [len(shifts), 1, 1, 1]
    shape[axis] = n
    return k * ramp.reshape(shape)


def centre(k, size):
    """The centred ``size x size`` crop of the last two axes."""
    h, w = k.shape[-2:]
    top, left = h // 2 - size // 2, w // 2 - size // 2
    return k[..., top : top + size, left : left + size]


def windows(k, window):
    """``(rows, taps, C)`` of every window of ``k (C, h, w)``."""
    view = sliding_window_view(k, window, axis=(1, 2))
    return view.transpose(1, 2, 3, 4, 0).reshape(-1, window[0] * window[1], len(k))


def reference(collapsed, calib, shifts, window=(5, 5), lam=1e-3, split=False):
    """``(S, C, h, w)`` slices from ``collapsed (C, h, w)`` and ``calib (S, C, ch, cw)``."""
    calib = shifted(calib.astype(np.complex128), shifts)
    s, c = calib.shape[:2]
    middle = window[0] * window[1] // 2
    each = [windows(x, window) for x in calib]
    targets = [a[:, middle] for a in each]
    if split:
        a = np.concatenate([x.reshape(len(x), -1) for x in each])
        rows = len(each[0])
        t = np.zeros((s * rows, s * c), np.complex128)
        for k in range(s):
            t[k * rows : (k + 1) * rows, k * c : (k + 1) * c] = targets[k]
    else:
        a = windows(calib.sum(0), window)
        a = a.reshape(len(a), -1)
        t = np.concatenate(targets, 1)
    n = a.shape[1]
    ridge = lam * np.linalg.norm(a.conj().T @ a) / n
    lhs = np.concatenate([a, np.sqrt(ridge) * np.eye(n)])
    w = np.linalg.lstsq(lhs, np.concatenate([t, np.zeros((n, s * c))]), rcond=None)[0]
    pad = [(0, 0), (window[0] // 2,) * 2, (window[1] // 2,) * 2]
    src = windows(np.pad(collapsed.astype(np.complex128), pad), window)
    out = (src.reshape(len(src), -1) @ w).T.reshape(s, c, *collapsed.shape[-2:])
    return shifted(out, -np.asarray(shifts, np.float64))


def rss(k):
    """The root sum of squares image of coil k-space ``(..., C, h, w)``."""
    x = np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho")
    return np.sqrt((np.abs(np.fft.fftshift(x, axes=(-2, -1))) ** 2).sum(-3))


def errors(separate, truth):
    """``(error, leakage)`` of ``separate(collapsed_input_slices) -> (S, C, h, w)``: the RSS error
    of each slice from the sum of all, and, for each slice alone at the input, the norm of what
    comes out in the other slices over its own norm. ``separate`` is linear in its input."""
    s = len(truth)
    out = separate(truth, range(s))
    error = [
        np.linalg.norm(rss(out[k]) - rss(truth[k])) / np.linalg.norm(rss(truth[k]))
        for k in range(s)
    ]
    leakage = []
    for j in range(s):
        alone = separate(truth, [j])
        others = [k for k in range(s) if k != j]
        leakage.append(np.linalg.norm(alone[others]) / np.linalg.norm(truth[j]))
    return error, leakage
