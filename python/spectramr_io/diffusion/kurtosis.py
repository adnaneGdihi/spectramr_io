"""Diffusion kurtosis imaging (Jensen et al. 2005, doi:10.1002/mrm.20508) by weighted linear least
squares (Veraart et al. 2013, doi:10.1016/j.neuroimage.2013.05.028)."""

from __future__ import annotations

import math
from typing import Any

from spectramr_io.diffusion.sphere import hemisphere
from spectramr_io.diffusion.table import CHUNK, gradients, unflatten, voxels

KURTOSIS = "diffusion:kurtosis"
#: ``(i, j)`` of the diffusion tensor as ``xx yy zz xy xz yz``, the order of ``dti_wls``.
PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
#: Exponents of the 15 elements of the kurtosis tensor.
QUARTIC = tuple((i, j, 4 - i - j) for i in range(4, -1, -1) for j in range(4 - i, -1, -1))
SPHERE, CIRCLE = 512, 64


def _monomials(d: Any) -> tuple[Any, Any]:
    """``(..., 6)`` and ``(..., 15)`` so that ``D(n) = m2 . D`` and ``W(n) = m4 . W``."""
    import torch

    m2 = torch.stack([d[..., i] * d[..., j] * (1 if i == j else 2) for i, j in PAIRS], -1)
    m4 = []
    for powers in QUARTIC:
        times = math.factorial(4) // math.prod(math.factorial(p) for p in powers)
        term = times
        for axis, p in enumerate(powers):
            term = term * d[..., axis] ** p
        m4.append(term)
    return m2, torch.stack(m4, -1)


def kurtosis(
    signal: Any, bvals: Any, bvecs: Any, *, reweight: int = 2, floor: float = 1e-4
) -> dict[str, Any]:
    """Maps of a series ``signal (E, *spatial)`` with ``bvals`` (s/mm^2) and ``bvecs (E, 3)``;
    ``direction`` and the tensors are in the frame of the ``bvecs``.

    Needs two nonzero shells and 15 directions. Returns ``md``, ``ad``, ``rd`` (mm^2/s), ``fa``,
    ``mk``, ``ak``, ``rk``, ``s0``, ``direction (3, ...)``, ``tensor (6, ...)``,
    ``kurtosis_tensor (15, ...)`` and ``valid``. A voxel with a sample at most ``floor`` times its
    peak, or a tensor that is not positive definite, is NaN with ``valid`` False."""
    from spectramr_io import dispatch

    return dispatch.op(
        KURTOSIS, signal, bvals=bvals, bvecs=bvecs, reweight=int(reweight), floor=float(floor)
    )


def kurtosis_run(
    signal: Any, *, bvals: Any, bvecs: Any, reweight: int, floor: float,
    frame: tuple[int, int] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The entry of ``diffusion:kurtosis`` on both backends: torch on the series' device."""
    import torch

    y, spatial = voxels(signal, "kurtosis")
    b, g = gradients(bvals, bvecs, y.shape[1], y.device, "kurtosis")
    b = b * 1e-3  # ms/um^2, so that D is in um^2/ms
    if reweight < 0:
        raise ValueError(f"kurtosis: reweight must be >= 0, got {reweight}")
    m2, m4 = _monomials(g)
    design = torch.cat([torch.ones_like(b)[:, None], -b[:, None] * m2, (b**2 / 6)[:, None] * m4], 1)
    scale = design.norm(dim=0).clamp(min=1e-30)
    if int(torch.linalg.matrix_rank(design / scale, rtol=1e-8)) < 22:
        raise ValueError(
            "kurtosis: the gradient table does not determine the 22 parameters: it needs b = 0, "
            "two nonzero shells and at least 15 directions"
        )
    out = [
        _chunk(y[i : i + CHUNK], design, scale, reweight, floor) for i in range(0, len(y), CHUNK)
    ]
    maps = {k: torch.cat([o[k] for o in out]) for k in out[0]}
    return {
        k: unflatten(v if k == "valid" else v.to(signal.dtype if signal.is_floating_point() else torch.float32), spatial)
        for k, v in maps.items()
    }  # fmt: skip


def _chunk(y: Any, design: Any, scale: Any, reweight: int, floor: float) -> dict[str, Any]:
    import torch

    peak = y.amax(1, keepdim=True)
    valid = (y > floor * peak).all(1) & (peak[:, 0] > 0)
    y = torch.where(valid[:, None], y, 1.0)
    z = y.log()
    x = design / scale
    w = (y / y.amax(1, keepdim=True)) ** 2
    for i in range(reweight + 1):
        normal = torch.einsum("ne,ei,ej->nij", w, x, x)
        chol, info = torch.linalg.cholesky_ex(normal)
        solvable = info == 0
        chol = torch.where(
            solvable[:, None, None], chol, torch.eye(22, dtype=y.dtype, device=y.device)
        )
        c = torch.cholesky_solve(((w * z) @ x)[..., None], chol)[..., 0]
        if i < reweight:
            fitted = c @ x.T
            w = torch.exp(2 * (fitted - fitted.amax(1, keepdim=True)))
    c = c / scale
    return _maps(c, valid & solvable)


def _maps(c: Any, valid: Any) -> dict[str, Any]:
    import torch

    d, v = c[:, 1:7], c[:, 7:]
    tensor = torch.stack(
        [d[:, 0], d[:, 3], d[:, 4], d[:, 3], d[:, 1], d[:, 5], d[:, 4], d[:, 5], d[:, 2]], 1
    ).reshape(-1, 3, 3)
    tensor = torch.where(valid[:, None, None], tensor, torch.eye(3, dtype=c.dtype, device=c.device))
    values, vectors = torch.linalg.eigh(tensor)  # ascending
    valid = valid & (values[:, 0] > 0)
    md = values.mean(1)
    spread = ((values - md[:, None]) ** 2).sum(1)
    fa = torch.sqrt(1.5 * spread / (values**2).sum(1).clamp(min=1e-30))

    def apparent(n: Any) -> Any:
        """K along the directions ``n (N, M, 3)``: ``MD^2 W(n) / D(n)^2``, ``v = MD^2 W``."""
        m2, m4 = _monomials(n)
        dn = (m2 * d[:, None]).sum(-1)
        return (m4 * v[:, None]).sum(-1) / dn**2

    sphere = torch.as_tensor(hemisphere(SPHERE), dtype=c.dtype, device=c.device)
    e1, e2, e3 = vectors[:, :, 2], vectors[:, :, 1], vectors[:, :, 0]
    angle = torch.arange(CIRCLE, dtype=c.dtype, device=c.device) * (math.pi / CIRCLE)
    ring = (
        torch.cos(angle)[None, :, None] * e2[:, None]
        + torch.sin(angle)[None, :, None] * e3[:, None]
    )
    mk = torch.cat(
        [apparent(sphere.expand(len(c), -1, -1)[:, i : i + 64]) for i in range(0, SPHERE, 64)], 1
    )
    out = {
        "md": md * 1e-3,
        "ad": values[:, 2] * 1e-3,
        "rd": values[:, :2].mean(1) * 1e-3,
        "fa": fa,
        "mk": mk.mean(1),
        "ak": apparent(e1[:, None])[:, 0],
        "rk": apparent(ring).mean(1),
        "s0": torch.exp(c[:, 0]),
        "direction": e1,
        "tensor": d * 1e-3,
        "kurtosis_tensor": v / (md**2).clamp(min=1e-30)[:, None],
    }
    nan = float("nan")
    out = {k: torch.where(valid.reshape(-1, *[1] * (x.dim() - 1)), x, nan) for k, x in out.items()}
    out["valid"] = valid
    return out
