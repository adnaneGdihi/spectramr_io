"""Constrained spherical deconvolution of a single shell (Tournier, Calamante & Connelly 2007,
doi:10.1016/j.neuroimage.2007.02.016)."""

from __future__ import annotations

import math
from typing import Any

from spectramr_io.diffusion.sphere import degrees_orders, harmonics, hemisphere
from spectramr_io.diffusion.table import CHUNK, gradients, unflatten, voxels

RESPONSE = "diffusion:response"
CSD = "diffusion:csd"
#: Directions on which the fibre distribution is held non-negative.
CONSTRAINT = 300


def _shell(b: Any, what: str) -> Any:
    """The diffusion weighted volumes, which must be one shell."""
    weighted = b > 0.01 * b.max()
    shell = b[weighted]
    if len(shell) == 0 or (shell.max() - shell.min()) > 0.05 * shell.max():
        raise ValueError(f"{what}: needs one shell (and b = 0 volumes); got other b-values")
    return weighted


def fibre_response(
    signal: Any, bvals: Any, bvecs: Any, *, mask: Any = None, lmax: int = 8, voxel_count: int = 300
) -> Any:
    """The signal of one fibre population as zonal harmonic coefficients ``(lmax/2 + 1,)``.

    Fitted over the voxels of ``mask (*spatial)``, else the ``voxel_count`` voxels of highest
    fractional anisotropy, each gradient table turned so that the voxel's main diffusion direction
    is ``z``. Needs ``b = 0`` volumes. Check that the chosen voxels are single-fibre white matter."""
    from spectramr_io import dispatch

    return dispatch.op(
        RESPONSE, signal, bvals=bvals, bvecs=bvecs, mask=mask, lmax=int(lmax),
        voxel_count=int(voxel_count),
    )  # fmt: skip


def response_run(
    signal: Any, *, bvals: Any, bvecs: Any, mask: Any, lmax: int, voxel_count: int,
    frame: tuple[int, int] | None = None,
) -> Any:  # fmt: skip
    """The entry of ``diffusion:response`` on both backends."""
    import torch

    y, spatial = voxels(signal, "fibre_response")
    b, g = gradients(bvals, bvecs, y.shape[1], y.device, "fibre_response")
    weighted = _shell(b, "fibre_response")
    if weighted.all():
        raise ValueError("fibre_response: needs at least one b = 0 volume")
    positive = (y > 0).all(1)
    # Tensor of every usable voxel: ln S = ln S0 - b g' D g.
    design = torch.stack(
        [torch.ones_like(b), *(-b * g[:, i] * g[:, j] * (1 if i == j else 2)
                               for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)))], 1
    )  # fmt: skip
    inverse = torch.linalg.pinv(design)
    c = torch.where(positive[:, None], y, 1.0).log() @ inverse.T
    d = c[:, [1, 4, 5, 4, 2, 6, 5, 6, 3]].reshape(-1, 3, 3)
    values, vectors = torch.linalg.eigh(d)
    spread = ((values - values.mean(1, keepdim=True)) ** 2).sum(1)
    fa = torch.sqrt(1.5 * spread / (values**2).sum(1).clamp(min=1e-30))
    fa = torch.where(positive & (values[:, 0] > 0), fa, -1.0)
    if mask is None:
        chosen = fa.topk(min(voxel_count, len(fa))).indices
        chosen = chosen[fa[chosen] > 0]
    else:
        if tuple(mask.shape) != spatial or mask.device != signal.device:
            raise ValueError(f"fibre_response: mask must be {spatial} on {signal.device}")
        chosen = torch.nonzero((mask.reshape(-1) != 0) & (fa > 0))[:, 0]
    if len(chosen) == 0:
        raise ValueError("fibre_response: no voxel with a usable tensor to fit")
    main = vectors[chosen, :, 2]
    cosine = (main @ g[weighted].T).clamp(-1, 1)
    turned = torch.stack([torch.sqrt(1 - cosine**2), torch.zeros_like(cosine), cosine], -1)
    zonal = [k for k, (_, m) in enumerate(degrees_orders(lmax)) if m == 0]
    basis = harmonics(turned.reshape(-1, 3), lmax)[:, zonal]
    target = y[chosen][:, weighted].reshape(-1, 1)
    return torch.linalg.lstsq(basis, target).solution[:, 0]


def csd(
    signal: Any, bvals: Any, bvecs: Any, response: Any, *, lmax: int = 8, penalty: float = 1.0,
    threshold: float = 0.1, iterations: int = 50,
) -> Any:  # fmt: skip
    """The fibre orientation distribution of a single-shell series as even harmonic coefficients
    ``(n, *spatial)``, in the frame of the ``bvecs`` (LPS for tracking): ``||A f - s||^2 + penalty^2 ||B f where the amplitude is below threshold
    of the first estimate's mean||^2``, ``penalty`` relative to the size of ``A``, iterated until
    the penalised directions stop changing. ``response`` is :func:`fibre_response`'s, with the same
    ``lmax``; more coefficients than directions are determined only by the constraint."""
    from spectramr_io import dispatch

    return dispatch.op(
        CSD, signal, bvals=bvals, bvecs=bvecs, response=response, lmax=int(lmax),
        penalty=float(penalty), threshold=float(threshold), iterations=int(iterations),
    )  # fmt: skip


def csd_run(
    signal: Any, *, bvals: Any, bvecs: Any, response: Any, lmax: int, penalty: float,
    threshold: float, iterations: int, frame: tuple[int, int] | None = None,
) -> Any:  # fmt: skip
    """The entry of ``diffusion:csd`` on both backends."""
    import torch

    y, spatial = voxels(signal, "csd")
    b, g = gradients(bvals, bvecs, y.shape[1], y.device, "csd")
    weighted = _shell(b, "csd")
    if not (penalty > 0 and 0 <= threshold < 1 and iterations >= 1):
        raise ValueError("csd: needs penalty > 0, 0 <= threshold < 1 and iterations >= 1")
    r = torch.as_tensor(response).to(y.device).double()
    order = degrees_orders(lmax)
    if r.shape != (lmax // 2 + 1,) or not (r[0] > 0):
        raise ValueError(f"csd: response must be ({lmax // 2 + 1},) with a positive first value")
    scale = torch.stack([r[deg // 2] * math.sqrt(4 * math.pi / (2 * deg + 1)) for deg, _ in order])
    a = harmonics(g[weighted], lmax) * scale
    con = harmonics(torch.as_tensor(hemisphere(CONSTRAINT), device=y.device), lmax)
    ata = a.T @ a
    weight = penalty**2 * ata.diagonal().sum() / (con**2).sum()
    outer = (con[:, :, None] * con[:, None, :]).reshape(len(con), -1)
    n = len(order)
    ridge = 1e-9 * ata.diagonal().mean() * torch.eye(n, dtype=torch.float64, device=y.device)
    low = len(degrees_orders(min(4, lmax)))
    y = y[:, weighted]
    out = []
    for start in range(0, len(y), CHUNK // 8):
        part = y[start : start + CHUNK // 8]
        rhs = part @ a
        # The first estimate: degrees up to 4 without the constraint.
        f = torch.zeros(len(part), n, dtype=torch.float64, device=y.device)
        small = ata[:low, :low] + ridge[:low, :low]
        f[:, :low] = torch.linalg.solve(small, rhs[:, :low].T).T
        level = threshold * (f @ con.T).mean(1, keepdim=True)
        below = None
        for i in range(iterations):
            now = f @ con.T < level
            if below is not None and i % 4 == 0 and bool((now == below).all()):
                break
            below = now
            normal = (weight * (now.double() @ outer)).reshape(-1, n, n) + ata + ridge
            chol, info = torch.linalg.cholesky_ex(normal)
            bad = info != 0
            chol = torch.where(
                bad[:, None, None], torch.eye(n, dtype=y.dtype, device=y.device), chol
            )
            f = torch.cholesky_solve(rhs[..., None], chol)[..., 0]
            f = torch.where(bad[:, None], float("nan"), f)
        out.append(f)
    return unflatten(torch.cat(out).to(torch.float32), spatial)
