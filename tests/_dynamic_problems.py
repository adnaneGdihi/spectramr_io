"""Problems and float64 references of the dynamic (k-t) solver tests."""

import numpy as np
import torch
from _solver_problems import line_mask, synthetic

E, H, W = 8, 32, 24


def moving(frames=E, h=H, w=W, noise=0.003, seed=0):
    """A disc that moves periodically over a still one: ``(kspace, mask, maps, truth)`` with an own
    line mask in every frame; ``kspace (E, C, H, W)`` holds noise where the mask is 1."""
    maps = synthetic(items=1, coils=4, h=h, w=w)[1]
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    still = 0.5 * (x**2 + y**2 < 0.8)
    turn = 2 * np.pi * torch.arange(frames) / frames
    at = 0.15 * turn.sin()[:, None, None]
    truth = (still + 1.0 * ((y - 0.2) ** 2 + (x - at) ** 2 < 0.06)).to(torch.complex64)
    lines = torch.cat([line_mask(w, 3, 5, seed=seed + e) for e in range(frames)])
    mask = lines[:, None].expand(frames, h, w).contiguous()
    g = torch.Generator().manual_seed(seed)
    k = dft2(maps.to(torch.complex128) * truth[:, None])
    k = k + noise * torch.randn(k.shape, dtype=k.dtype, generator=g)
    return (k * mask[:, None]).to(torch.complex64), mask, maps, truth


def dft2(x, inverse=False):
    f = torch.fft.ifft2 if inverse else torch.fft.fft2
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    return torch.fft.fftshift(f(x, norm="ortho"), dim=(-2, -1))


class Dense:
    """The SENSE problem in complex128, computed apart from the solver."""

    def __init__(self, k, mask, maps):
        self.k, self.maps = k.to(torch.complex128), maps.to(torch.complex128)
        self.mask = mask.double()[:, None]
        self.b = self.adjoint(self.k)

    def adjoint(self, k):
        return (self.maps.conj() * dft2(self.mask * k, inverse=True)).sum(1)

    def forward(self, x):
        return self.mask * dft2(self.maps * x[:, None])

    def normal(self, x):
        return self.adjoint(self.forward(x))

    def fit(self, x):
        return 0.5 * float((self.forward(x) - self.mask * self.k).abs().square().sum())


def frames_dft(x, inverse=False):
    f = torch.fft.ifft if inverse else torch.fft.fft
    return f(x, dim=0, norm="ortho")


def same(x, inverse=False):
    return x


def penalty(x, lam, p, transform):
    """``lam / (2 - 2p) sum |F x|^(2 - 2p)``."""
    a = 2 - 2 * p
    return lam / a * float((transform(x).abs() ** a).sum())


def stationarity(d, x, lam, p, transform, x_ref=None):
    """The residual of the weighted system whose weights are those of ``x``."""
    base = torch.zeros_like(d.b) if x_ref is None else x_ref.to(torch.complex128)
    b = transform(d.b - d.normal(base))
    c = transform(x.to(torch.complex128) - base)
    w = c.abs() ** p
    q = torch.where(w > 0, c / w.clamp_min(1e-300), 0)
    left = w * transform(d.b - d.normal(x.to(torch.complex128))) - lam * q
    return float(torch.linalg.vector_norm(left) / torch.linalg.vector_norm(w * b))


def irls(d, lam, sets, cg, p=0.5, transform=frames_dft, x_ref=None):
    """Reweighted least squares in float64, ``lam`` absolute, from the solver's own start."""
    base = torch.zeros_like(d.b) if x_ref is None else x_ref.to(torch.complex128)
    start = d.b - d.normal(base)
    b, c = transform(start), transform(start)
    for _ in range(sets):
        w = c.abs() ** p
        q = torch.where(w > 0, c / w.clamp_min(1e-300), 0)

        def matrix(v, w=w):
            return w * transform(d.normal(transform(w * v, True))) + lam * v

        r = w * b - matrix(q)
        s, rr = r.clone(), float(r.abs().square().sum())
        for _ in range(cg):
            m = matrix(s)
            a = rr / float((s.conj() * m).real.sum())
            q, r = q + a * s, r - a * m
            new = float(r.abs().square().sum())
            s, rr = r + new / rr * s, new
        c = w * q
    return base + transform(c, True)


def lattice(frames, w, accel, centre=0, h=H):
    """Every ``accel``-th line from an offset that moves over the frames, and ``centre`` lines."""
    line = torch.arange(w)
    m = torch.stack([(line + f) % accel == 0 for f in range(frames)])
    m[:, w // 2 - centre // 2 : w // 2 - centre // 2 + centre] = True
    return m.float()[:, None].expand(frames, h, w).contiguous()


def low_resolution(k, maps, centre):
    """The coil combination of the ``centre`` middle lines, Hann-filtered: training data."""
    w = k.shape[-1]
    window = torch.zeros(w)
    at = w // 2 - centre // 2
    window[at : at + centre] = torch.hann_window(centre + 2, periodic=False)[1:-1]
    x = (maps.conj() * dft2(k * window, inverse=True)).sum(1)
    return (x / maps.abs().square().sum(1).clamp_min(1e-3)).to(torch.complex64)


def tsao(k, mask, maps, training, noise, x_ref=None):
    """k-t SENSE as published, ``x_ref + M^2 A^H (A M^2 A^H + noise)^-1 (y - A x_ref)``, over the
    dense encoding of the x-f coefficients; ``M = |F (training - x_ref)|``."""
    e, c, h, w = k.shape
    base = torch.zeros((e, h, w), dtype=torch.complex128)
    base = base if x_ref is None else x_ref.to(torch.complex128)
    d = Dense(k, mask, maps)
    on = mask[:, None].expand(k.shape).reshape(-1) > 0
    unit = torch.eye(h * w, dtype=torch.complex128).reshape(h * w, 1, h, w)
    space = dft2(d.maps * unit).reshape(h * w, c * h * w).T
    turn = frames_dft(torch.eye(e, dtype=torch.complex128), True)
    a = torch.einsum("tf,sr->tsfr", turn, space).reshape(e * c * h * w, e * h * w)[on]
    m2 = frames_dft(training.to(torch.complex128) - base).abs().square().reshape(-1)
    y = (d.k - d.forward(base)).reshape(-1)[on]
    gram = (a * m2) @ a.conj().T
    gram.diagonal().add_(noise)
    c_xf = m2 * (a.conj().T @ torch.linalg.solve(gram, y))
    return base + frames_dft(c_xf.reshape(e, h, w), True)
