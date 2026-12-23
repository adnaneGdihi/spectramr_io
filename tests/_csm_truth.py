"""The parity criterion of the coil-map tests: closeness to a float64 reference.

The reference is spectraMR's original Python loop, transcribed here in torch. spectraMR's own
``estimate_csm_power_iter`` now calls this library, so comparing against it would compare the
library with itself, and its ``ifft2c`` returned complex64 for complex128 input until 2026-12.
One transcription serves both precisions: complex64 is "the owner", complex128 the truth.

The loop fixes no phase, so its complex64 maps sit up to ~4e-3 (relative) and ~2e-5 (after
removing the per-pixel common phase) from its complex128 maps on real M4Raw, and two float32
implementations sit about as far from each other. Each result is therefore compared with the
complex128 run, and must be no further from it than ``FACTOR`` times the complex64 run
(``FACTOR_REL`` for the raw distance) plus a small floor (``check``).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

#: How far from the float64 reference a result may sit, in units of the owner's own distance.
#: The gauge-free distance is the stable one; the raw distance is dominated by the few pixels
#: where the smoothed inner product nearly cancels and its phase is ill-conditioned, so two
#: float32 implementations land there at unrelated points of the same error scale.
FACTOR = 2.0
FACTOR_REL = 10.0
FLOOR_REL = 2e-5
FLOOR_GAUGE = 2e-6
#: A complex128 result against the reference (same start, float64 throughout).
TOL_F64 = 1e-8


def _np(t):
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().resolve_conj().numpy()
    return np.asarray(t)


def relerr(got, want) -> float:
    g, w = _np(got).astype(np.complex128), _np(want).astype(np.complex128)
    return float(np.abs(g - w).max() / max(np.abs(w).max(), 1e-30))


def gauge(got, want) -> float:
    g, w = _np(got).astype(np.complex128), _np(want).astype(np.complex128)
    ip = (g * w.conj()).sum(axis=1, keepdims=True)
    ph = ip / np.maximum(np.abs(ip), 1e-30)
    return float(np.abs(g - w * ph).max() / max(np.abs(w).max(), 1e-30))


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


def owner_power_iter(k, kernel_size, num_iter=10, seed=0, work=None, start=None):
    """The owner's loop in dtype ``work``, its start drawn on ``k``'s device in dtype ``start``
    (both default to ``k``'s)."""
    if k.dim() == 5:
        b, c, h, w, d = k.shape
        flat = k.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)
        out = owner_power_iter(flat, kernel_size, num_iter, seed, work, start)
        return out.view(b, d, c, h, w).permute(0, 2, 3, 4, 1)
    b, c, h, w = k.shape
    work = work or k.dtype
    gen = torch.Generator(device=k.device).manual_seed(seed)
    v = torch.randn(b, 1, h, w, c, dtype=start or k.dtype, device=k.device, generator=gen).to(work)
    x = ifft2c(k.to(work)).permute(0, 2, 3, 1).unsqueeze(1)
    v = v / (torch.norm(v, dim=-1, keepdim=True) + 1e-8)
    box = torch.ones(1, 1, kernel_size, kernel_size, dtype=x.real.dtype, device=k.device)
    box = box / kernel_size**2
    pad = kernel_size // 2
    for _ in range(num_iter):
        inner = torch.sum(torch.conj(x) * v, dim=-1)
        re, im = (F.conv2d(p, box, padding=pad)[..., :h, :w] for p in (inner.real, inner.imag))
        nv = x * torch.complex(re, im).unsqueeze(-1)
        v = nv / (torch.norm(nv, dim=-1, keepdim=True) + 1e-8)
    return v.squeeze(1).permute(0, 3, 1, 2)


def power_iter_truth(k, kernel_size, num_iter=10, seed=0):
    return owner_power_iter(k, kernel_size, num_iter, seed, torch.complex128)


def unit_rss(maps, eps=1e-8):
    return maps / torch.sqrt((maps.abs() ** 2).sum(1, keepdim=True) + eps)


def owner_calibrated(k, log_scaled, acs, kernel_size, eps=1e-8, work=None):
    """The owner's ``estimate_smaps_calibrated(method="power_iter")`` in dtype ``work``."""
    work = work or k.dtype
    lin = decompress_kspace_log(k.to(work)) if log_scaled else k.to(work)
    maps = owner_power_iter(confine_to_acs(lin, acs), kernel_size, start=k.dtype)
    return unit_rss(maps, eps)


def calibrated_truth(k, log_scaled, acs, kernel_size, eps=1e-8):
    return owner_calibrated(k, log_scaled, acs, kernel_size, eps, torch.complex128)


def bound_fractions(got, owner_out, truth) -> tuple[float, float]:
    """The raw and the phase-free distance of ``got`` from ``truth``, as fractions of their bounds."""
    rel = FACTOR_REL * relerr(owner_out, truth) + FLOOR_REL
    free = FACTOR * gauge(owner_out, truth) + FLOOR_GAUGE
    return relerr(got, truth) / rel, gauge(got, truth) / free


def check(tag, got, owner_out, truth) -> None:
    """``got`` is at most ``FACTOR`` times as far from ``truth`` as the owner (plus a floor)."""
    ro, go = relerr(owner_out, truth), gauge(owner_out, truth)
    r, g = relerr(got, truth), gauge(got, truth)
    print(
        f"PARITY {tag} ours_vs_f64 rel={r:.3e} gauge={g:.3e} "
        f"owner_vs_f64 rel={ro:.3e} gauge={go:.3e} ours_vs_owner rel={relerr(got, owner_out):.3e}"
    )
    assert r <= FACTOR_REL * ro + FLOOR_REL, f"{tag}: rel {r:.3e} vs owner {ro:.3e}"
    assert g <= FACTOR * go + FLOOR_GAUGE, f"{tag}: gauge {g:.3e} vs owner {go:.3e}"


def check_f64(tag, got, truth) -> None:
    r, g = relerr(got, truth), gauge(got, truth)
    print(f"PARITY {tag} ours_vs_f64 rel={r:.3e} gauge={g:.3e}")
    assert r < TOL_F64, f"{tag}: rel {r:.3e}"
