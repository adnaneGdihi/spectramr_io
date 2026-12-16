"""The parity criterion of the coil-map tests: closeness to a float64 transcription of the owner.

The owner's power iteration runs in float32 and fixes no phase, so its maps already sit up to
~3e-3 (relative) and ~2e-5 (after removing the per-pixel common phase) from the same loop run in
float64 on real M4Raw, and two float32 implementations sit about as far from each other. Comparing
against the owner directly therefore needs a tolerance as loose as its own error. Instead each
result is compared with the float64 reference, and must be no further from it than ``FACTOR``
times the owner's own distance (``FACTOR_REL`` for the raw distance) plus a small floor
(``check``). The owner's float64 path cannot be
used as the reference: its box kernel is float32, so ``conv2d`` raises on complex128 input.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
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


def power_iter_truth(k, kernel_size, num_iter=10, seed=0, start_dtype=None):
    """``estimate_csm_power_iter`` in float64 from the owner's CPU start, drawn in the input's
    dtype as the owner draws it (or ``start_dtype``) and upcast."""
    from spectramr.infrastructure.physics.fft_ops import ifft2c

    if k.dim() == 5:
        b, c, h, w, d = k.shape
        flat = k.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)
        out = power_iter_truth(flat, kernel_size, num_iter, seed, start_dtype)
        return out.view(b, d, c, h, w).permute(0, 2, 3, 4, 1)
    b, c, h, w = k.shape
    x = ifft2c(k.to(torch.complex128)).permute(0, 2, 3, 1).unsqueeze(1)
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn(b, 1, h, w, c, dtype=start_dtype or k.dtype, generator=gen).to(torch.complex128)
    v = v / (torch.norm(v, dim=-1, keepdim=True) + 1e-8)
    box = torch.ones(1, 1, kernel_size, kernel_size, dtype=torch.float64) / kernel_size**2
    pad = kernel_size // 2
    for _ in range(num_iter):
        inner = torch.sum(torch.conj(x) * v, dim=-1, keepdim=True).squeeze(-1)
        re, im = (F.conv2d(p, box, padding=pad)[..., :h, :w] for p in (inner.real, inner.imag))
        nv = x * torch.complex(re, im).unsqueeze(-1)
        v = nv / (torch.norm(nv, dim=-1, keepdim=True) + 1e-8)
    return v.squeeze(1).permute(0, 3, 1, 2)


def unit_rss(maps, eps=1e-8):
    return maps / torch.sqrt((maps.abs() ** 2).sum(1, keepdim=True) + eps)


#: Where the owner tree keeps ``decompress_kspace_log``: ``data.normalization`` from gan_mri
#: 1684ee6a88 (the retire line), ``data.transforms.normalization`` on dev before it.
_DECOMPRESS_HOMES = (
    "spectramr.data.normalization.kspace_log",
    "spectramr.data.transforms.normalization",
)


def decompress_kspace_log(k):
    """The owner tree's ``decompress_kspace_log``; skips, naming both homes, when it has neither."""
    for home in _DECOMPRESS_HOMES:
        try:
            module = importlib.import_module(home)
        except ModuleNotFoundError as e:
            if e.name is None or not home.startswith(e.name):
                raise  # a dependency of the owner module is missing, not the module
            continue
        if hasattr(module, "decompress_kspace_log"):
            return module.decompress_kspace_log(k)
    pytest.skip(f"the spectraMR owner tree has no decompress_kspace_log in {_DECOMPRESS_HOMES}")


def calibrated_truth(k, log_scaled, acs, kernel_size, eps=1e-8):
    """``estimate_smaps_calibrated(method="power_iter")`` in float64."""
    from spectramr.infrastructure.physics.coil_sensitivity import confine_to_acs

    lin = k.to(torch.complex128)
    if log_scaled:
        lin = decompress_kspace_log(lin)
    maps = power_iter_truth(confine_to_acs(lin, acs), kernel_size, start_dtype=k.dtype)
    return unit_rss(maps, eps)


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
