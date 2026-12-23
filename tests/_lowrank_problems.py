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


def bart(command, *arrays, **named):
    """``bart <command> <inputs> out``; a keyword names the array an option reads, or skip without the toolbox at ``$BART_TOOLBOX_PATH``."""
    root = os.environ.get("BART_TOOLBOX_PATH")
    if not root or not os.path.exists(f"{root}/bart"):
        pytest.skip("needs BART at $BART_TOOLBOX_PATH")
    if f"{root}/python" not in sys.path:
        sys.path.append(f"{root}/python")
    from bart import bart as run

    out = run(1, command, *arrays, **named)
    assert run.ERR == 0, getattr(run, "stderr", "bart failed")
    assert isinstance(out, np.ndarray), subprocess
    return out


def to_bart(k, mask, maps):
    """BART's dims ``(x, y, z, coil, map, echo)`` of ``(E, C, H, W)`` k-space, its pattern and maps."""
    y = (k * mask[:, None]).permute(2, 3, 1, 0).numpy()[:, :, None, :, None, :]
    p = mask.permute(1, 2, 0).numpy()[:, :, None, None, None, :].astype(np.complex64)
    s = maps[0].permute(1, 2, 0).numpy()[:, :, None, :]
    return np.asfortranarray(y), np.asfortranarray(p), np.asfortranarray(s)


def dft(e):
    """The orthonormal DFT matrix along the frames."""
    return np.fft.fft(np.eye(e), axis=0, norm="ortho")


def soft(a, t):
    return a * np.maximum(1 - t / np.maximum(np.abs(a), 1e-30), 0)


def temporal_soft(x, t):
    """``F^H soft(F x, t)`` along the frames of ``x (E, ...)``, and ``||F x'||_1``."""
    f = dft(x.shape[0])
    c = soft(np.tensordot(f, np.asarray(x, np.complex128), 1), t)
    return np.tensordot(f.conj().T, c, 1), np.abs(c).sum()


def l_plus_s(x, lam_l, lam_s, n):
    """FISTA in float64 on fully sampled data (``A = I``, ``||[I I]||^2 = 2``)."""
    x = np.asarray(x, np.complex128)
    point = now = np.stack([x, np.zeros_like(x)])
    t = 1.0
    for _ in range(n):
        g = point - 0.5 * (point.sum(0) - x)
        low = svt(torch.from_numpy(g[0]), 0.5 * lam_l)[0].numpy()
        new = np.stack([low, temporal_soft(g[1], 0.5 * lam_s)[0]])
        then, t = t, (1 + np.sqrt(1 + 4 * t * t)) / 2
        point, now = new + (then - 1) / t * (new - now), new
    norm = svt(torch.from_numpy(now[0]), 0.0)[1]
    value = 0.5 * np.abs(now.sum(0) - x).__pow__(2).sum() + lam_l * norm
    return now, value + lam_s * np.abs(np.tensordot(dft(len(x)), now[1], 1)).sum()


def subspace(k, mask, maps, phi, mu):
    """The dense least-squares solution ``c (K, h, w)`` of ``A Phi c = y`` with ``mu``."""
    e, _, h, w = k.shape
    n = h * w
    identity = torch.eye(n, dtype=torch.complex128).reshape(n, 1, h, w)
    coil = fft2c_double(maps.to(torch.complex128) * identity)
    blocks = [(coil * mask[f]).reshape(n, -1).T.numpy() for f in range(e)]
    a = np.concatenate(
        [np.concatenate([phi[f, j] * blocks[f] for j in range(phi.shape[1])], 1) for f in range(e)]
    )
    y = (k * mask[:, None]).reshape(-1).numpy().astype(np.complex128)
    normal = a.conj().T @ a + mu * np.eye(a.shape[1])
    c = np.linalg.solve(normal, a.conj().T @ y)
    return torch.from_numpy(c.reshape(phi.shape[1], h, w))


def fft2c_double(x):
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    return torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))


def hankel(x, k):
    """The block-Hankel matrix of ``x (C, H, W)``: a row per window position, a column per
    ``(coil, a, b)``."""
    windows = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(1, 2))
    return windows.transpose(1, 2, 0, 3, 4).reshape(windows.shape[1] * windows.shape[2], -1)


def unhankel(m, coils, h, w, k):
    """The mean of the entries of ``m`` that hold each sample."""
    down, across = h - k + 1, w - k + 1
    m = m.reshape(down, across, coils, k, k)
    out, count = np.zeros((coils, h, w), complex), np.zeros((h, w))
    for a in range(k):
        for b in range(k):
            out[:, a : a + down, b : b + across] += m[:, :, :, a, b].transpose(2, 0, 1)
            count[a : a + down, b : b + across] += 1
    return out / count


def sake(y, mask, kernel, iterations, rank=None, threshold=None):
    """SAKE in float64 with a full eigendecomposition every iteration: ``(k-space,
    data residual, energy beyond the kept values)``."""
    y = y.numpy().astype(np.complex128)
    m = mask.numpy() > 0
    x = np.where(m, y, 0)
    for _ in range(iterations):
        lifted = hankel(x, kernel)
        w, v = np.linalg.eigh(lifted.conj().T @ lifted)
        kept = w > threshold**2 * w[-1] if rank is None else np.arange(len(w)) >= len(w) - rank
        v = v[:, kept]
        z = unhankel((lifted @ v) @ v.conj().T, *y.shape, kernel)
        x = np.where(m, y, z)
    data = np.linalg.norm(np.where(m, z - y, 0)) / np.linalg.norm(np.where(m, y, 0))
    return torch.from_numpy(x), data, 1 - w[kept].sum() / w.sum()
