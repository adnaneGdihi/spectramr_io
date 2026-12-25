"""Nonlinear gradient coils: the field of each gradient axis is not quite linear in position, so
spins are encoded somewhere else than where they are while the reconstruction assumes the ideal
field. The result is SIMULATED data."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from spectramr_io.scanner_fields import HARMONICS

__all__ = ["GradientNonlinearity"]

#: Step of the derivative, in units of the reference radius.
_STEP = 1e-5


@dataclass(frozen=True)
class GradientNonlinearity:
    """``x``, ``y`` and ``z`` hold, per gradient axis, millimetres of each real solid harmonic of
    ``scanner_fields.HARMONICS`` at ``radius_mm``: under a gradient along x a spin at ``r``
    precesses as if it sat at ``x + sum c_h H_h(r / radius_mm)``. The local b value is that of
    the gradient the spin sees. Slice excitation stays flat."""

    x: Mapping[str, float] = field(default_factory=dict)
    y: Mapping[str, float] = field(default_factory=dict)
    z: Mapping[str, float] = field(default_factory=dict)
    radius_mm: float = 100.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.radius_mm) and self.radius_mm > 0):
            raise ValueError(
                f"gradient nonlinearity: radius_mm must be above 0, got {self.radius_mm}"
            )
        for name in ("x", "y", "z"):
            terms = dict(getattr(self, name))
            if unknown := sorted(set(terms) - set(HARMONICS)):
                raise ValueError(
                    f"gradient nonlinearity: unknown harmonics {unknown} of axis {name}; "
                    f"known: {sorted(HARMONICS)}"
                )
            if not all(math.isfinite(v) for v in terms.values()):
                raise ValueError(f"gradient nonlinearity: axis {name} holds a non-finite value")
            object.__setattr__(self, name, {k: float(v) for k, v in terms.items()})

    def linear(self) -> bool:
        """True when no coefficient differs from 0."""
        return not any(v for terms in (self.x, self.y, self.z) for v in terms.values())

    def block(self, where_mm: Any) -> Any:
        """``(9, n)`` float32 at ``(3, n)`` float64 positions (mm): the displacement in metres,
        then ``[xx, yy, zz, 2xy, 2xz, 2yz]`` of ``J J^T``, ``J = d(encoded) / d(position)``."""
        import torch

        u = where_mm / self.radius_mm
        d = u.new_zeros(u.shape)
        jac = torch.eye(3, dtype=u.dtype, device=u.device)[:, :, None].repeat(1, 1, u.shape[1])
        for c in range(3):
            # Central differences: of a cubic they are off by about _STEP^2. A complex step is
            # not safe here, since a complex integer power goes through the polar form.
            plus, minus = u.clone(), u.clone()
            plus[c] += _STEP
            minus[c] -= _STEP
            for a, terms in enumerate((self.x, self.y, self.z)):
                for name, mm in terms.items():
                    slope = (HARMONICS[name](*plus) - HARMONICS[name](*minus)) / (2 * _STEP)
                    jac[a, c] += mm / self.radius_mm * slope
                    if c == 0:
                        d[a] += mm * HARMONICS[name](*u)
        metric = [(jac[a] * jac[b]).sum(dim=0) * (1.0 if a == b else 2.0)
                  for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]  # fmt: skip
        return torch.cat([d * 1e-3, torch.stack(metric)]).float()
