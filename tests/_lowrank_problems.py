"""Problems and references of the low-rank solver tests."""

import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import fft2c, line_mask, m4raw

H, W = 16, 12


def series(singular, h=H, w=W, seed=0):
    """``(E, h, w)`` complex64 whose pixels-by-frames matrix has the singular values ``singular``."""
    g = np.random.default_rng(seed)

    def basis(n, k):
        a = g.standard_normal((n, k)) + 1j * g.standard_normal((n, k))
        return np.linalg.qr(a)[0]

    e = len(singular)
    m = (basis(h * w, e) * np.asarray(singular)) @ basis(e, e).conj().T
    return torch.from_numpy(m.T.reshape(e, h, w).astype(np.complex64))


def full(x):
    """``x`` as fully sampled single-coil k-space ``(E, 1, H, W)`` and its mask: ``A^H y = x``."""
    return fft2c(x)[:, None], torch.ones(x.shape[-2:])


def svt(x, t):
    """Singular value thresholding of the pixels-by-frames matrix of ``x (E, h, w)``, float64."""
    m = x.numpy().astype(np.complex128).reshape(x.shape[0], -1).T
    u, s, vh = np.linalg.svd(m, full_matrices=False)
    out = (u * np.maximum(s - t, 0)) @ vh
    return torch.from_numpy(out.T.reshape(x.shape)), np.maximum(s - t, 0).sum()


def block_svt(x, t, b):
    """:func:`svt` of every ``b x b`` block from the origin."""
    out = torch.zeros(x.shape, dtype=torch.complex128)
    norm = 0.0
    for i in range(0, x.shape[1], b):
        for j in range(0, x.shape[2], b):
            part = x[:, i : i + b, j : j + b]
            out[:, i : i + b, j : j + b], s = svt(part, t)
            norm += s
    return out, norm


def repetitions(accel=3):
    """Three repetitions of one M4Raw T1 slice as frames, ``(3, 4, 256, 256)``, each with its own
    line mask, and the maps ``(1, 4, 256, 256)``."""
    h5py = pytest.importorskip("h5py")
    maps = m4raw()[1]
    from _solver_problems import VAL

    frames = []
    for r in (1, 2, 3):
        with h5py.File(VAL / f"2022061203_T10{r}.h5", "r") as f:
            frames.append(torch.from_numpy(f["kspace"][8]))
    mask = torch.stack([line_mask(256, accel, 20, seed=r).expand(256, 256) for r in range(3)])
    return torch.stack(frames), mask, maps


def bart(command, *arrays):
    """``bart <command> <inputs> out``, or skip without the toolbox at ``$BART_TOOLBOX_PATH``."""
    root = os.environ.get("BART_TOOLBOX_PATH")
    if not root or not os.path.exists(f"{root}/bart"):
        pytest.skip("needs BART at $BART_TOOLBOX_PATH")
    if f"{root}/python" not in sys.path:
        sys.path.append(f"{root}/python")
    from bart import bart as run

    out = run(1, command, *arrays)
    assert run.ERR == 0, getattr(run, "stderr", "bart failed")
    assert isinstance(out, np.ndarray), subprocess
    return out


def to_bart(k, mask, maps):
    """BART's dims ``(x, y, z, coil, map, echo)`` of ``(E, C, H, W)`` k-space, its pattern and maps."""
    y = (k * mask[:, None]).permute(2, 3, 1, 0).numpy()[:, :, None, :, None, :]
    p = mask.permute(1, 2, 0).numpy()[:, :, None, None, None, :].astype(np.complex64)
    s = maps[0].permute(1, 2, 0).numpy()[:, :, None, :]
    return np.asfortranarray(y), np.asfortranarray(p), np.asfortranarray(s)
