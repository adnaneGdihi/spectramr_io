"""MR elastography: the wave harmonic, filters against compression and drift, and the direct
inversion of the Helmholtz equation (Oliphant et al. 2001, doi:10.1002/1522-2594(200102)45:2<299;
Manduca et al. 2001, doi:10.1016/s1361-8415(00)00039-6). Torch on the device of the input."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from spectramr_io.exact_gradient import exactly

__all__ = ["curl", "highpass", "invert", "wave_harmonic"]


def wave_harmonic(phase: Any, *, mask: Any = None, unwrap: bool = True) -> Any:
    """The complex first harmonic ``(*spatial)`` of wave images ``phase (T, *spatial)`` (radians),
    ``T >= 3`` offsets evenly spaced over one period, in the unit of the phase.

    With ``unwrap`` each offset is unwrapped in space (``unwrap_quality``, 2-D or 3-D) and then
    voxelwise across the offsets, which needs a change below half a turn from one to the next."""
    import torch

    from spectramr_io import solvers

    if phase.is_complex() or phase.dim() < 3 or phase.shape[0] < 3:
        raise ValueError("wave_harmonic: phase must be real (T >= 3, *spatial) of 2 or 3 axes")
    x = phase.float()
    if unwrap:
        name = {3: "unwrap_quality", 4: "unwrap_quality_3d"}.get(x.dim())
        if name is None:
            raise ValueError("wave_harmonic: unwrapping takes 2 or 3 spatial axes")
        x = solvers.solve(name, torch.complex(torch.cos(x), torch.sin(x)), mask=mask).outputs[
            "phase"
        ]
        step = x.diff(dim=0)
        turns = torch.round(step / (2 * math.pi)).cumsum(0)
        x = torch.cat([x[:1], x[1:] - 2 * math.pi * turns])
    n = x.shape[0]
    angle = torch.arange(n, device=x.device, dtype=x.dtype) * (-2 * math.pi / n)
    basis = torch.complex(torch.cos(angle), torch.sin(angle)) * (2 / n)
    return (basis.reshape(-1, *[1] * (x.dim() - 1)) * x).sum(0)


def highpass(field: Any, voxel: Sequence[float], cutoff: float, *, order: int = 4) -> Any:
    """``field (..., *spatial)`` with the last ``len(voxel)`` axes filtered by a radial Butterworth
    high-pass of ``cutoff`` cycles per mm, against compression waves and drift. The field is mirrored
    at its borders first."""
    import torch

    n = len(voxel)
    if n not in (2, 3) or field.dim() < n or not cutoff > 0 or order < 1:
        raise ValueError("highpass: needs 2 or 3 voxel sizes (mm), cutoff > 0 and order >= 1")
    dims = tuple(range(-n, 0))
    x = field
    for d in dims:
        x = torch.cat([x, x.flip(d)], d)
    axes = [
        torch.fft.fftfreq(x.shape[d], float(v), device=x.device, dtype=torch.float32)
        for d, v in zip(dims, voxel, strict=True)
    ]
    radius = sum(g**2 for g in torch.meshgrid(*axes, indexing="ij")).sqrt()
    gain = 1 - 1 / (1 + (radius / cutoff) ** (2 * order))
    y = torch.fft.ifftn(torch.fft.fftn(x, dim=dims) * gain, dim=dims)
    y = y[(..., *[slice(0, field.shape[d]) for d in dims])]
    return y if field.is_complex() else y.real


def _along(x: Any, weights: Any, dim: int) -> Any:
    """``x`` correlated with ``weights`` along ``dim``, only where the window fits."""
    import torch

    if x.is_complex():
        return torch.complex(_along(x.real, weights, dim), _along(x.imag, weights, dim))
    return exactly(lambda v: v.unfold(dim, len(weights), 1) @ weights, x)


def _stencil(x: Any, order: int, dim: int, whole: bool) -> Any:
    """The fourth-order central difference of ``order`` 0, 1 or 2 along ``dim``, per sample.
    Order 0 is the sample itself; it is cut out where ``whole`` (all finite), else convolved so that
    a non-finite sample spoils its whole stencil."""
    if order == 0 and whole:
        return x.narrow(dim, 2, x.shape[dim] - 4).contiguous()
    weights = ((0, 0, 12, 0, 0), (1, -8, 0, 8, -1), (-1, 16, -30, 16, -1))[order]
    return _along(x, x.real.new_tensor(weights) / 12, dim)


def _derivative(x: Any, orders: Sequence[int], whole: bool) -> Any:
    """The derivative of ``orders`` (one per trailing axis), cropped by 2 on each side of all."""
    for axis, order in enumerate(orders):
        x = _stencil(x, order, axis - len(orders), whole)
    return x


def curl(field: Any, voxel: Sequence[float]) -> Any:
    """The curl ``(3, X-4, Y-4, Z-4)`` (per metre times the field's unit) of a displacement
    ``(3, X, Y, Z)``, its components along the three axes; ``voxel`` in mm. It removes compression
    waves. Fourth-order differences; the result is 2 voxels smaller on every side."""
    import torch

    if field.dim() != 4 or field.shape[0] != 3 or len(voxel) != 3 or min(field.shape[1:]) < 5:
        raise ValueError("curl: needs a field (3, X, Y, Z) of 5 voxels or more and 3 voxel sizes")
    x = field.to(torch.complex64 if field.is_complex() else torch.float32)
    whole = bool(x.isfinite().all())
    parts = []
    for i in range(3):
        a, b = (i + 1) % 3, (i + 2) % 3
        da = _derivative(x[b], [int(d == a) for d in range(3)], whole) / (voxel[a] * 1e-3)
        db = _derivative(x[a], [int(d == b) for d in range(3)], whole) / (voxel[b] * 1e-3)
        parts.append(da - db)
    return torch.stack(parts)


def invert(
    displacement: Any, voxel: Sequence[float], *, frequency: float, density: float = 1000.0,
    smooth: float = 1.0, average: int = 5,
) -> dict[str, Any]:  # fmt: skip
    """The complex shear modulus ``G`` of ``-density omega^2 u = G laplacian(u)``.

    ``displacement`` is a harmonic ``(*spatial)`` or several components ``(C, *spatial)`` (their
    equations are solved together), real or complex, over ``len(voxel)`` = 2 or 3 axes; ``voxel``
    mm, ``frequency`` Hz, ``density`` kg/m^3. The field is first smoothed by a Gaussian of
    ``smooth`` voxels (0 for none), which both sides of the equation see alike; ``G`` is the
    least-squares solution over ``average`` voxels per axis. Returns ``storage`` and ``loss`` (Pa),
    ``magnitude``, ``angle`` (of G, radians), ``speed`` (m/s) and ``residual`` (relative misfit), NaN
    at the borders and where the field is flat."""
    import torch

    n = len(voxel)
    x = displacement if displacement.dim() == n + 1 else displacement[None]
    if n not in (2, 3) or x.dim() != n + 1 or average < 1 or average % 2 == 0 or not smooth >= 0:
        raise ValueError(
            "invert: needs (C, *spatial) over 2 or 3 voxel sizes, an odd average and smooth >= 0"
        )
    if not (frequency > 0 and density > 0 and min(voxel) > 0):
        raise ValueError("invert: frequency, density and voxel sizes must be positive")
    radius = math.ceil(3 * smooth)
    edge = radius + 2 + average // 2
    if min(x.shape[1:]) <= 2 * edge:
        raise ValueError(f"invert: every axis needs more than {2 * edge} voxels")
    x = x.to(torch.complex64)
    if radius:
        t = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
        gauss = torch.exp(-0.5 * (t / smooth) ** 2)
        for d in range(n):
            x = _along(x, gauss / gauss.sum(), d - n)
    whole = bool(x.isfinite().all())
    value = _derivative(x, [0] * n, whole)
    laplacian = sum(
        _derivative(x, [2 * (d == a) for d in range(n)], whole) / (voxel[a] * 1e-3) ** 2
        for a in range(n)
    )
    scale = density * (2 * math.pi * frequency) ** 2
    box = torch.ones(average, device=x.device)

    def total(t: Any) -> Any:
        t = t.sum(0)
        for d in range(n):
            t = _along(t, box, d - n)
        return t

    below = total(laplacian.abs() ** 2)
    g = -scale * total(laplacian.conj() * value) / below.clamp(min=1e-30)
    power = total((value.abs() * scale) ** 2)
    residual = (1 - (g.abs() ** 2 * below / power.clamp(min=1e-30))).clamp(min=0).sqrt()
    magnitude = g.abs()
    maps = {
        "storage": g.real,
        "loss": g.imag,
        "magnitude": magnitude,
        "angle": torch.atan2(g.imag, g.real),
        "speed": torch.sqrt(2 * magnitude**2 / (density * (g.real + magnitude).clamp(min=1e-30))),
        "residual": residual,
    }
    shape = displacement.shape[-n:]
    inside = tuple(slice(edge, s - edge) for s in shape)
    good = (below > 0) & (power > 0)
    out = {}
    for name, m in maps.items():
        full = torch.full(shape, float("nan"), device=x.device)
        full[inside] = torch.where(good, m, float("nan"))
        out[name] = full
    return out
