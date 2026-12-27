"""What the coil-map tests compare with: known sensitivities, and the local covariance in float64.

The first truth is an object seen through sensitivities that are given (``Head``), so a map is right
or wrong without another estimator. The second is the definition of the method, written with torch in
complex128 from the coil images: ``largest_eigenvector`` (``torch.linalg.eigh`` of the box-filtered
covariance) and ``power_steps`` (the same power steps and phase as the library).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _np(t):
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().resolve_conj().numpy()
    return np.asarray(t)


def relerr(got, want) -> float:
    g, w = _np(got).astype(np.complex128), _np(want).astype(np.complex128)
    return float(np.abs(g - w).max() / max(np.abs(w).max(), 1e-30))


def _centred(fft, x):
    dims = (-2, -1)
    return torch.fft.fftshift(fft(torch.fft.ifftshift(x, dim=dims), dim=dims, norm="ortho"), dims)


def fft2c(x):
    """Centred orthonormal FFT over the last two axes, in the input's precision."""
    return _centred(torch.fft.fft2, x)


def ifft2c(k):
    return _centred(torch.fft.ifft2, k)


def confine_to_acs(k, acs):
    """``k`` with every bin outside the centred ``acs x acs`` block set to zero."""
    h, w = k.shape[-2:]
    a, b = min(acs, h), min(acs, w)
    i, j = h // 2 - a // 2, w // 2 - b // 2
    out = torch.zeros_like(k)
    out[..., i : i + a, j : j + b] = k[..., i : i + a, j : j + b]
    return out


def decompress_kspace_log(k):
    """Inverse of ``log1p`` on the magnitude, with the owner's ceiling and floor."""
    m = k.abs()
    return k * (torch.expm1(m.clamp(max=30.0)) / m.clamp_min(1e-8))


class Head:
    """An ellipse with structure, a phase and a dark hole in the field of eight ring coils.

    ``maps`` ``(1, C, n, n)`` are the unit-norm sensitivities, ``inside`` the object, ``kspace`` its
    coil data with 5 % complex noise.
    """

    def __init__(self, n: int = 128, coils: int = 8, seed: int = 1) -> None:
        g = torch.Generator().manual_seed(seed)
        line = torch.linspace(-1, 1, n, dtype=torch.float64)
        y, x = torch.meshgrid(line, line, indexing="ij")
        s = []
        for c in range(coils):
            a = 2 * math.pi * c / coils
            r2 = (x - 1.3 * math.cos(a)) ** 2 + (y - 1.3 * math.sin(a)) ** 2
            turn = a + 1.2 * (x * math.cos(a) + y * math.sin(a))
            s.append(torch.exp(-r2 / 1.6) * torch.exp(1j * turn))
        maps = torch.stack(s)[None]
        self.maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
        self.inside = (x / 0.75) ** 2 + (y / 0.9) ** 2 < 1
        body = self.inside * (1 + 0.5 * torch.sin(9 * x) * torch.cos(7 * y))
        body[(x - 0.2) ** 2 + (y + 0.1) ** 2 < 0.02] = 0.05
        self.image = body * torch.exp(1j * (0.8 * x * y + 0.5 * x))
        noise = torch.randn(maps.shape, dtype=torch.complex128, generator=g)
        self.kspace = (fft2c(self.maps * self.image) + 0.05 * noise).to(torch.complex64)

    def error(self, maps) -> float:
        """RMS over the object of the sine between the map and the true sensitivity vectors."""
        return sine(maps, self.maps)[0][self.inside].pow(2).mean().sqrt().item()

    def whirls(self, maps) -> int:
        """Pixel squares inside the object around which the phase of the maps against the true
        ones turns by a full circle."""
        q = torch.angle((self.maps.conj() * maps.cpu()).sum(1))[0]
        d = lambda t, dim: torch.remainder(torch.diff(t, dim=dim) + math.pi, 2 * math.pi) - math.pi  # noqa: E731
        a, b = d(q, 0), d(q, 1)
        turn = a[:, :-1] + b[1:] - a[:, 1:] - b[:-1]
        m = self.inside
        square = m[1:, 1:] & m[:-1, 1:] & m[1:, :-1] & m[:-1, :-1]
        return int(((turn.abs() > 3) & square).sum())


def sine(a, b):
    """``(B, H, W)``: the sine of the angle between the coil vectors of ``a`` and ``b``."""
    a, b = (t.cpu().to(torch.complex128) for t in (a, b))
    a, b = (t / t.abs().pow(2).sum(1, keepdim=True).sqrt().clamp_min(1e-30) for t in (a, b))
    return (1 - (a.conj() * b).sum(1).abs().clamp(max=1) ** 2).sqrt()


def coil_images_over_rss(k):
    """The coil images over their RSS: the maps without any averaging over neighbours."""
    x = ifft2c(k)
    return x / x.abs().pow(2).sum(1, keepdim=True).sqrt().clamp_min(1e-30)


def covariance(x, kernel_size):
    """``(B, H, W, C, C)``: ``x x^H`` averaged over the window that starts ``k // 2`` before the
    pixel, the image padded with zeros."""
    b, c, h, w = x.shape
    r = torch.einsum("bchw,bdhw->bcdhw", x, x.conj()).reshape(-1, 1, h, w)
    box = torch.ones(1, 1, kernel_size, kernel_size, dtype=x.real.dtype) / kernel_size**2
    re, im = (
        F.conv2d(p, box, padding=kernel_size // 2)[..., :h, :w].reshape(b, c, c, h, w)
        for p in (r.real.contiguous(), r.imag.contiguous())
    )
    return torch.complex(re, im).permute(0, 3, 4, 1, 2)


def largest_eigenvector(k, kernel_size):
    r = covariance(ifft2c(k.cpu().to(torch.complex128)), kernel_size)
    return torch.linalg.eigh(r)[1][..., -1].permute(0, 3, 1, 2)


def reference(x):
    """``(B, C)``: 64 power steps on each slice's covariance from its first coil with at least half
    the energy of the strongest."""
    g = torch.einsum("bchw,bdhw->bcd", x, x.conj())
    d = g.diagonal(dim1=1, dim2=2).real
    first = (d >= 0.5 * d.amax(1, keepdim=True)).int().argmax(1)
    many = torch.linalg.matrix_power(g / d.sum(1)[:, None, None], 64)
    r = many[torch.arange(len(g)), :, first]
    return r / torch.linalg.norm(r, dim=1, keepdim=True)


def power_steps(k, kernel_size, num_iter=10):
    """The library's maps in complex128 (without its restart where the reference sees nothing)."""
    if k.dim() == 5:
        return torch.stack([power_steps(t, kernel_size, num_iter) for t in k.unbind(-1)], -1)
    x = ifft2c(k.cpu().to(torch.complex128))
    r = covariance(x, kernel_size)
    ref = reference(x)[:, None, None, :]
    v = ref.expand(r.shape[:-1])
    for _ in range(num_iter):
        v = (r @ v[..., None])[..., 0]
        v = v / torch.linalg.norm(v, dim=-1, keepdim=True)
    p = (ref.conj() * v).sum(-1, keepdim=True)
    return (v * p.conj() / p.abs()).permute(0, 3, 1, 2)


def calibrated_truth(k, log_scaled, acs, kernel_size, eps=1e-8):
    """``estimate_smaps_calibrated(method="power_iter")``: decompress, confine, estimate, unit RSS."""
    k = k.cpu().to(torch.complex128)
    lin = decompress_kspace_log(k) if log_scaled else k
    maps = power_steps(confine_to_acs(lin, acs), kernel_size)
    return maps / torch.sqrt((maps.abs() ** 2).sum(1, keepdim=True) + eps)


def hann(size, acs):
    """``(size,)``: the Hann window over the centred ``acs`` bins, 1 at DC, zero elsewhere."""
    n = min(acs, size)
    offset = torch.arange(size, dtype=torch.float64) - size // 2
    kept = (offset >= -(n // 2)) & (offset < n - n // 2)
    return torch.where(kept, 0.5 + 0.5 * torch.cos(2 * math.pi * offset / n), 0.0)


def rss_truth(k, log_scaled=False, acs=24, eps=1e-8):
    """``estimate_smaps_calibrated(method="rss")``: decompress, the coil images of the windowed
    centre of k-space over their coil norm, unit RSS."""
    k = k.cpu().to(torch.complex128)
    lin = decompress_kspace_log(k) if log_scaled else k
    x = ifft2c(lin * torch.outer(hann(k.shape[-2], acs), hann(k.shape[-1], acs)))
    x = x / (torch.linalg.vector_norm(x, dim=1, keepdim=True) + 1e-8)
    return x / torch.sqrt((x.abs() ** 2).sum(1, keepdim=True) + eps)


def check(tag, got, truth, tol) -> None:
    r = relerr(got, truth)
    print(f"PARITY {tag} rel={r:.3e}")
    assert r < tol, f"{tag}: {r:.3e}"
