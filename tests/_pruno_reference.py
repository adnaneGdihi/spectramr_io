"""PRUNO written from its definition in float64 NumPy: null vectors of the calibration matrix by
SVD, then the unsampled values by dense least squares over circular null operations."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def calibration(block, window):
    """``(windows, taps * C)``: every window of ``block (C, h, w)``."""
    view = sliding_window_view(block, window, axis=(1, 2)).transpose(1, 2, 3, 4, 0)
    return view.reshape(-1, window[0] * window[1] * len(block))


def singular_values(block, window):
    return np.linalg.svd(calibration(block, window), compute_uv=False)


def null_vectors(block, window, threshold):
    """``(K, wh, ww, C)`` null vectors of the windows of ``block (C, h, w)``."""
    _, s, vh = np.linalg.svd(calibration(block, window), full_matrices=False)
    null = vh[s < threshold * s[0]].conj()
    return null.reshape(-1, *window, len(block))


def operate(null, y):
    """``(N y)[k, r] = sum_{t, c} null[k, t, c] y[c, r + t]``, circular."""
    _, wh, ww, _ = null.shape
    shifted = np.stack([np.roll(y, (-i, -j), (1, 2)) for i in range(wh) for j in range(ww)])
    return np.einsum("ktc,tcij->kij", null.reshape(len(null), wh * ww, -1), shifted)


def reference(y, mask, block, window=(5, 5), threshold=0.02):
    """Coil k-space ``(C, h, w)``: sampled values of ``y`` held, the rest minimising
    ``||N x||``, the calibration the columns ``block`` of ``y``."""
    y = y.astype(np.complex128)
    null = null_vectors(y[..., block], window, threshold)
    data = y * mask
    free = np.flatnonzero(np.broadcast_to(mask == 0, y.shape))
    columns = []
    for at in free:
        e = np.zeros(y.size, np.complex128)
        e[at] = 1
        columns.append(operate(null, e.reshape(y.shape)).ravel())
    a = np.stack(columns, 1)
    x = np.linalg.lstsq(a, -operate(null, data).ravel(), rcond=None)[0]
    out = data.copy().ravel()
    out[free] = x
    return out.reshape(y.shape)
