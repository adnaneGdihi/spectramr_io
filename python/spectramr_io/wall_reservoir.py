r"""Walls that take up blood in systole and give it back in diastole: the reservoir of ``VesselNet.reservoir``. SIMULATED.

Every free end follows a waveform of its own (that of the net, if it names none) and the walls of the named parts hold the difference:

.. math:: Q_{in}(t) = \sum_e Q_e(t) + \dot V(t) , \quad \oint \dot V \, dt = 0 .

**Where.** A wall with one speed ``c`` of the pulse wave has the compliance ``A / (\rho c^2)`` per length (Bramwell and Hill), so the blood goes into
the sections in proportion to their area: the same divergence in every cell of these parts, ``-\dot V / V_0``. The lumen is not drawn wider.

**When.** The reservoir answers everywhere at once and has no delay; ``pulse_wave`` alone owns the delay. The blood that travels between two sections
lies in the same walls, so :func:`held` counts both: what has come in and not yet gone out at the ends.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from spectramr_io.vessel_flow import waveform

__all__ = ["BLOOD_KG_M3", "MMHG_PA", "held", "part_ml", "uptake"]

#: Density of blood. ASSUMPTION.
BLOOD_KG_M3 = 1060.0
MMHG_PA = 133.322
#: Phases at which the volume in the walls is looked for.
_FINE = 480


def uptake(whole: np.ndarray, ends: np.ndarray, taken: list[float]) -> np.ndarray:
    """What the walls take up over the flow of the net at each frame: the waveform ``whole`` of the net less those of the groups of
    ends ``(group, frame)``, which take the shares ``taken`` of the mean flow."""
    return whole - np.asarray(taken) @ ends


def part_ml(net: Any, part: str) -> float:
    """The volume of the lumen of ``part``."""
    path = net.parts[part]
    s = path.places_mm
    return float(np.trapezoid(math.pi * (path.radius_mm * path.scale_at(s)) ** 2, s)) * 1e-3


def held(net: Any, vessel: Any) -> dict[str, float]:
    """The largest change over the beat ``vessel`` of the blood between the start and the ends of ``net``, as ``share_of_stroke`` and with a ``pulse``,
    which knows the beat and the stiffness, in ``ml``, with the ``compliance_ml_mmhg`` of the reservoir and the ``pulse_pressure_mmhg`` that the two make."""
    from spectramr_io.pulse_wave import ways_mm

    at = (np.arange(_FINE) + 0.5) / _FINE
    shape = lambda v, late=0.0: np.array([waveform(v, s) for s in (at - late) % 1.0])  # noqa: E731
    whole = shape(vessel)
    stays = whole / whole.mean()
    starts = ways_mm(net) if net.pulse else {}
    for name, share in net.outflow.items():
        late = net.pulse.share(starts[name] + net.parts[name].places_mm[-1]) if net.pulse else 0.0
        own = shape(net.waves.get(name, vessel), late)
        stays = stays - share * own / own.mean()
    volume = np.cumsum(stays) / _FINE
    out = {"share_of_stroke": float(np.ptp(volume))}
    if net.pulse:
        first = net.parts[net.reference]
        flow = (
            float(whole.mean()) * math.pi * (first.radius_mm / 10) ** 2 / net.inflow[net.reference]
        )
        ml = out["share_of_stroke"] * flow * net.pulse.rr_ms * 1e-3
        lumen = sum(part_ml(net, p) for p in net.reservoir)
        compliance = lumen * MMHG_PA / (BLOOD_KG_M3 * net.pulse.speed_m_s**2)
        out |= {"ml": ml, "compliance_ml_mmhg": compliance, "pulse_pressure_mmhg": ml / compliance}
    return out
