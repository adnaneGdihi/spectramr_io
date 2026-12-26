"""NODDI (Zhang et al. 2012, doi:10.1016/j.neuroimage.2012.03.072): sticks with a Watson
orientation distribution, a hindered extracellular tensor with tortuosity, and free water. Fitted
by grid search and refinement with the direction taken from the diffusion tensor."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from spectramr_io.diffusion.table import gradients, unflatten, voxels

NODDI = "diffusion:noddi"
#: Fixed diffusivities (mm^2/s) of the paper's in vivo protocol.
D_PARALLEL, D_FREE = 1.7e-3, 3.0e-3
#: Largest even Legendre degree, quadrature points, voxels at once.
LMAX, NODES, AT_ONCE = 16, 96, 256
KAPPA = (1.0 / 32, 64.0)


def _quadrature(device: Any) -> tuple[Any, Any, Any]:
    """Gauss-Legendre nodes and weights on (0, 1) and ``P_l`` of even ``l`` there ``(L, Q)``."""
    import torch

    x, w = np.polynomial.legendre.leggauss(NODES)
    x, w = (x + 1) / 2, w / 2
    p = np.stack([np.polynomial.legendre.Legendre.basis(k)(x) for k in range(0, LMAX + 1, 2)])
    to = lambda a: torch.tensor(a, dtype=torch.float64, device=device)  # noqa: E731
    return to(x), to(w), to(p)


def _watson(kappa: Any, quad: Any) -> Any:
    """``<P_l(n . mu)>`` of the Watson distribution, ``(*kappa, L)``."""
    import torch

    x, w, p = quad
    density = torch.exp(kappa[..., None] * (x**2 - 1)) * w
    return (density @ p.T) / density.sum(-1, keepdim=True)


def _signals(
    b: Any, cos: Any, vic: Any, kappa: Any, quad: Any, sticks: Any
) -> Any:  # fmt: skip
    """The tissue signal ``(B, K, V, E)`` for ``vic (B|1, K, V)``, ``kappa (B|1, K)`` and the cosines
    ``cos (B, E)`` between gradients and the main direction."""
    import torch

    f = _watson(kappa, quad)  # (B|1, K, L)
    degrees = torch.arange(0, LMAX + 1, 2, device=b.device)
    legendre = [torch.ones_like(cos), cos]
    for deg in range(2, LMAX + 1):
        legendre.append(((2 * deg - 1) * cos * legendre[-1] - (deg - 1) * legendre[-2]) / deg)
    legendre = torch.stack(legendre[::2], -1)  # (B, E, L)
    # Funk-Hecke: sum_l (2l+1) r_l f_l P_l, r_l = int_0^1 exp(-b d x^2) P_l(x) dx.
    weight = (2 * degrees + 1) * sticks * legendre  # (B, E, L)
    inner = f.expand(len(cos), -1, -1) @ weight.transpose(1, 2)  # (B, K, E)
    tau = (1 + 2 * f[..., 1]) / 3  # <(n . mu)^2>
    perp = D_PARALLEL * (1 - vic)
    spread = D_PARALLEL - perp
    across = perp + spread * ((1 - tau) / 2)[..., None]
    along = perp + spread * tau[..., None]
    c2 = cos[:, None, None] ** 2
    outer = torch.exp(-b * (across[..., None] + (along - across)[..., None] * c2))
    return vic[..., None] * inner[:, :, None] + (1 - vic[..., None]) * outer


def _search(y: Any, tissue: Any, water: Any) -> tuple[Any, Any, Any]:
    """The best free water fraction of every atom of ``tissue (B, K, V, E)`` and the flat index of
    the best atom: ``(index (B,), viso (B,), cost (B,))``."""

    gap = water - tissue
    rest = y[:, None, None] - tissue
    viso = ((rest * gap).sum(-1) / (gap**2).sum(-1).clamp(min=1e-12)).clamp(0, 1)
    cost = ((rest - viso[..., None] * gap) ** 2).sum(-1).flatten(1)
    best, index = cost.min(1)
    return index, viso.flatten(1).gather(1, index[:, None])[:, 0], best


def noddi(signal: Any, bvals: Any, bvecs: Any) -> dict[str, Any]:
    """Maps of a series ``signal (E, *spatial)`` with ``b = 0`` volumes and at least two shells.

    Returns ``vic`` (intracellular fraction of the tissue), ``odi`` (orientation dispersion, 0 to
    1), ``kappa``, ``viso`` (free water fraction), ``s0``, ``direction (3, ...)`` (frame of the
    ``bvecs``), ``residual``
    (RMS of S/S0) and ``valid``. Intrinsic diffusivities are fixed at the paper's in vivo values."""
    from spectramr_io import dispatch

    return dispatch.op(NODDI, signal, bvals=bvals, bvecs=bvecs)


def noddi_run(
    signal: Any, *, bvals: Any, bvecs: Any, frame: tuple[int, int] | None = None
) -> dict[str, Any]:
    """The entry of ``diffusion:noddi`` on both backends."""
    import torch

    raw, spatial = voxels(signal, "noddi")
    device = raw.device
    b, g = gradients(bvals, bvecs, raw.shape[1], device, "noddi")
    zero = b <= 0.01 * b.max()
    weighted = b[~zero]
    if not zero.any() or len(weighted) == 0 or weighted.max() < 1.2 * weighted.min():
        raise ValueError("noddi: needs b = 0 volumes and at least two shells")
    s0 = raw[:, zero].mean(1)
    valid = (s0 > 0) & torch.isfinite(raw).all(1)
    y = torch.where(valid[:, None], raw / s0.clamp(min=1e-30)[:, None], 0.0)
    # Main direction: the tensor of the lowest shell, where the Gaussian model is closest.
    use = zero | (b <= 1.5 * weighted.min())
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    design = torch.stack(
        [torch.ones_like(b)] + [-b * g[:, i] * g[:, j] * (1 if i == j else 2) for i, j in pairs], 1
    )[use]
    c = y[:, use].clamp(min=1e-4).log() @ torch.linalg.pinv(design).T
    d = c[:, [1, 4, 5, 4, 2, 6, 5, 6, 3]].reshape(-1, 3, 3)
    mu = torch.linalg.eigh(d)[1][:, :, 2]
    quad = _quadrature(device)
    x, w, p = quad
    sticks = (torch.exp(-b[:, None] * D_PARALLEL * x**2) * w) @ p.T  # (E, L)
    water = torch.exp(-b * D_FREE)
    low, high = math.log(KAPPA[0]), math.log(KAPPA[1])
    log_kappa = torch.linspace(low, high, 24, dtype=torch.float64, device=device)
    fraction = torch.linspace(0, 1, 41, dtype=torch.float64, device=device)
    step_k, step_v = (high - low) / 23, 1 / 40
    offsets = torch.linspace(-1, 1, 9, dtype=torch.float64, device=device)
    found = []
    for start in range(0, len(y), AT_ONCE):
        part = y[start : start + AT_ONCE]
        cos = (mu[start : start + AT_ONCE] @ g.T).clamp(-1, 1)
        kappa = log_kappa.exp()[None]
        vic = fraction[None, None].expand(1, len(log_kappa), -1)
        index, viso, cost = _search(part, _signals(b, cos, vic, kappa, quad, sticks), water)
        best_k = log_kappa[index // len(fraction)]
        best_v = fraction[index % len(fraction)]
        half_k, half_v = step_k, step_v
        for _ in range(3):
            ks = (best_k[:, None] + half_k * offsets).clamp(low, high)
            vs = (best_v[:, None] + half_v * offsets).clamp(0, 1)
            atoms = _signals(b, cos, vs[:, None].expand(-1, 9, -1), ks.exp(), quad, sticks)
            index, viso, cost = _search(part, atoms, water)
            best_k = ks.gather(1, (index // 9)[:, None])[:, 0]
            best_v = vs.gather(1, (index % 9)[:, None])[:, 0]
            half_k, half_v = half_k / 4, half_v / 4
        found.append(torch.stack([best_v, best_k.exp(), viso, (cost / len(b)).sqrt()], 1))
    out = torch.cat(found)
    vic, kappa, viso, residual = out.unbind(1)
    maps = {
        "vic": vic,
        "odi": torch.atan(1 / kappa) * (2 / math.pi),
        "kappa": kappa,
        "viso": viso,
        "s0": s0,
        "direction": mu,
        "residual": residual,
    }
    dtype = signal.dtype if signal.is_floating_point() else torch.float32
    result = {
        k: unflatten(
            torch.where(valid.reshape(-1, *[1] * (v.dim() - 1)), v, float("nan")).to(dtype), spatial
        )
        for k, v in maps.items()
    }
    result["valid"] = unflatten(valid, spatial)
    return result
