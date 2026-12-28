r"""Blood flow, blood volume and deoxyhaemoglobin behind a functional signal: the balloon model. SIMULATED.

Without a :class:`Balloon` the fall of R2* of a region is its response times a size. With one the response is that of the
blood flow :math:`f`, relative to rest, and the venous volume :math:`v` and the deoxyhaemoglobin :math:`q` follow
(Buxton; equations as in Stephan et al. 2007, 10.1016/j.neuroimage.2007.07.040):

.. math::
   \tau \dot v = f - v^{1/\alpha}, \qquad
   \tau \dot q = f \frac{1 - (1 - E_0)^{1/f}}{E_0} - v^{1/\alpha} \frac{q}{v}.

The fall of R2* is :math:`4.3\,\vartheta_0 E_0 V_0 (1 - q)`. Its size stays that of the ``FunctionalSpec``: :math:`V_0` is what
makes sustained activity reach it, and ``record`` holds it. Flow also brings fresh water into the slice, which raises the
signal as a T1 of :math:`1/T_1 + (f - 1) F_0/\lambda` would (``flow_t1``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from spectramr_io.tissue_flow import CBF, PARTITION

__all__ = ["Balloon", "BalloonState", "extraction", "steady_state"]

#: Step of the integration, and how long before the first time it starts, s.
_STEP, _BEFORE_S = 0.05, 40.0
#: Frequency offset at the surface of a deoxygenated vessel at 1.5 T, 1/s (10.1016/j.neuroimage.2007.07.040), in proportion to
#: the field.
_THETA_15 = 40.3
#: The least flow, over that at rest, that the model is used for. Assumption.
_LEAST = 0.2


def extraction(flow: Any, rest: float) -> Any:
    """The share of the oxygen that blood gives off at ``flow`` over rest."""
    return 1.0 - (1.0 - rest) ** (1.0 / flow)


def steady_state(flow: Any, balloon: Balloon) -> tuple[Any, Any]:
    """``(v, q)`` of sustained ``flow`` over rest."""
    v = flow**balloon.alpha
    return v, v * extraction(flow, balloon.extraction) / balloon.extraction


@dataclass(frozen=True)
class Balloon:
    """``flow_change`` is the rise of blood flow over rest at sustained activity (rest: at one standard deviation);
    ``transit_s`` the time blood takes through the veins (tau), ``alpha`` the exponent of volume against flow, ``extraction`` the
    oxygen extraction at rest (0.4 in the source of the equations). ``flow_t1`` lets flow act on T1. The others are assumptions."""

    flow_change: float = 0.5
    transit_s: float = 2.0
    alpha: float = 0.38
    extraction: float = 0.4
    flow_t1: bool = True

    def __post_init__(self) -> None:
        if not (math.isfinite(self.flow_change) and 0 < self.flow_change <= 2):
            raise ValueError(f"Balloon: flow_change must be in (0, 2], got {self.flow_change}")
        if not (math.isfinite(self.transit_s) and self.transit_s >= 10 * _STEP):
            raise ValueError(
                f"Balloon: transit_s must be at least {10 * _STEP} s, got {self.transit_s}"
            )
        for name in ("alpha", "extraction"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"Balloon: {name} must be in (0, 1), got {getattr(self, name)}")

    def rest_volume(self, falls: np.ndarray, field_t: float) -> list[float]:
        """The venous blood volume at rest that sustained falls ``falls`` of R2*, 1/s, need."""
        rate = 4.3 * _THETA_15 * field_t / 1.5 * self.extraction
        return [float(c / (rate * self._full(c))) for c in falls]

    def sustained(self, sizes: np.ndarray) -> np.ndarray:
        """The flow over rest at sustained activity of regions whose R2* falls by ``sizes``."""
        return 1.0 + np.where(np.asarray(sizes) < 0, -1.0, 1.0) * self.flow_change

    def _full(self, fall: float) -> float:
        """``1 - q`` of sustained activity, below 0 where the flow falls."""
        return 1.0 - float(steady_state(1.0 + math.copysign(self.flow_change, fall), self)[1])

    def respond(
        self, courses: Callable[[np.ndarray], np.ndarray], sizes: np.ndarray, times: np.ndarray
    ) -> BalloonState:
        """The state at ``times`` of regions whose blood flow follows ``courses(t)`` ``(*t.shape, region)`` in units of
        ``flow_change``, up where the fall ``sizes`` of R2* is positive and down where it is negative."""
        first = min(0.0, float(times.min())) - _BEFORE_S
        grid = np.arange(first, float(times.max()) + 2 * _STEP, _STEP)
        flow = 1.0 + (self.sustained(sizes) - 1.0) * courses(grid)
        if flow.size and flow.min() < _LEAST:
            raise ValueError(
                f"Balloon: the blood flow of a region falls to {flow.min():.2f} of rest, below {_LEAST}; lower flow_change"
            )
        volume, blood = self._integrated(flow)

        def at(y: np.ndarray) -> np.ndarray:
            out = np.empty((*times.shape, y.shape[1]))
            for i in range(y.shape[1]):
                out[..., i] = np.interp(times, grid, y[:, i])
            return out

        full = np.array([self._full(c) for c in sizes])
        return BalloonState(at(flow), at(volume), at(blood), np.asarray(sizes) / full)

    def _integrated(self, flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(v, q)`` along ``flow`` ``(time, region)``, by the midpoint rule from the state at rest."""
        rest, power, rate = self.extraction, 1.0 / self.alpha, _STEP / self.transit_s
        inflow = flow * extraction(flow, rest) / rest
        between = 0.5 * (flow[1:] + flow[:-1]), 0.5 * (inflow[1:] + inflow[:-1])
        v, q = np.ones(flow.shape[1]), np.ones(flow.shape[1])
        volumes, bloods = np.ones_like(flow), np.ones_like(flow)
        for i in range(len(flow) - 1):
            out = v**power
            v_half = v + 0.5 * rate * (flow[i] - out)
            q_half = q + 0.5 * rate * (inflow[i] - out * q / v)
            out = v_half**power
            v = v + rate * (between[0][i] - out)
            q = q + rate * (between[1][i] - out * q_half / v_half)
            volumes[i + 1], bloods[i + 1] = v, q
        return volumes, bloods

    def record(self, sizes: np.ndarray, field_t: float) -> dict:
        return {
            **asdict(self), "rest_volume": self.rest_volume(sizes, field_t), "status": "assumption",
            "equations": "10.1016/j.neuroimage.2007.07.040", "simulated": "SIMULATED",
        }  # fmt: skip


@dataclass(frozen=True)
class BalloonState:
    """``flow``, ``volume`` and ``deoxyhaemoglobin`` over their values at rest, ``(*times.shape, region)``; ``per_unit`` is the
    fall of R2* in 1/s of each region per unit of deoxyhaemoglobin lost."""

    flow: np.ndarray
    volume: np.ndarray
    deoxyhaemoglobin: np.ndarray
    per_unit: np.ndarray

    @property
    def falls(self) -> np.ndarray:
        """The fall of R2* in 1/s."""
        return self.per_unit * (1.0 - self.deoxyhaemoglobin)


def flow_gain(contrast: Any, t1_ms: Any, flow: np.ndarray) -> np.ndarray:
    """The signal of regions with ``t1_ms`` ``(region,)`` at ``flow`` ``(..., region)`` over rest, over that at rest, in the
    steady state of ``contrast``. The flow at rest is that of cortical grey matter."""
    import torch

    from spectramr_io.contrast_signal import signal

    rest = torch.as_tensor(np.asarray(t1_ms, dtype=np.float64))
    per_ms = CBF["cortical_grey"] / 6000.0 / PARTITION * 1e-3
    t1 = 1.0 / (1.0 / rest + torch.as_tensor(flow - 1.0) * per_ms)
    t2 = torch.full_like(t1, 1e6)
    return (signal(contrast, t1, t2) / signal(contrast, rest.expand_as(t1), t2)).numpy()
