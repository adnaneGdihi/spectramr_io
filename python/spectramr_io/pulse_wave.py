r"""The pulse wave along a net of vessels: the beat arrives later the further a cell lies from the heart. SIMULATED.

A cell at the way ``x`` along the axes from the start of the net has the waveform of its vessel ``x / c`` later, with one speed ``c`` for
the whole net. By 4D flow, ``c`` in the aorta is 5.4 +- 0.9 m/s below 45 years, 7.2 +- 1.1 between 45 and 65, and 9.4 +- 1.8 above
(Jarvis 2022, doi:10.1002/jmri.28045).

The mean flow over the beat is that of the net and conserved. At one moment two sections carry the flow of two moments of the beat;
the walls between them hold the difference, which the drawn lumen does not show. No wave is reflected or damped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["SPEED_M_S", "PulseWave", "delayed", "ways_mm"]

#: ``(up to this age, mean, standard deviation)`` in m/s, doi:10.1002/jmri.28045.
SPEED_M_S = ((45.0, 5.4, 0.9), (65.0, 7.2, 1.1), (math.inf, 9.4, 1.8))
#: Steps of the beat in which delays are told apart.
_STEPS = 256


@dataclass(frozen=True)
class PulseWave:
    """A wave of ``speed_m_s`` in a beat of ``rr_ms``."""

    speed_m_s: float
    rr_ms: float = 900.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.speed_m_s) and 1.0 <= self.speed_m_s <= 30.0):
            raise ValueError(f"PulseWave: speed_m_s must be in [1, 30], got {self.speed_m_s}")
        if not (math.isfinite(self.rr_ms) and self.rr_ms > 0):
            raise ValueError(f"PulseWave: rr_ms must be positive, got {self.rr_ms}")

    def share(self, way_mm: Any) -> Any:
        """The delay over ``way_mm`` as a share of the beat."""
        return way_mm / self.speed_m_s / self.rr_ms


def ways_mm(net: Any) -> dict[str, float]:
    """The way along the axes from the start of the net to the beginning of each part, the shortest in a loop."""
    joins = net.joins()
    out = dict.fromkeys(net.inflow, 0.0)
    todo = list(out)
    while todo:
        name = todo.pop(0)
        for a, at_a, b, at_b in joins:
            way = out[name] + at_a - at_b
            if a == name and (b not in out or way < out[b] - 1e-6) and b not in net.inflow:
                out[b] = max(0.0, way)
                todo.append(b)
    return {n: out.get(n, 0.0) for n in net.parts}


def delayed(waves: Any, net: Any, vessel: Any, frames: int, part: Any, along_mm: Any) -> Any:
    """``waves`` (``vessel_waves.RowWaves``) with a row for every delay of the cells at ``along_mm`` on ``part``."""
    import torch

    from spectramr_io.vessel_waves import RowWaves, wave_of_groups

    start = along_mm.new_tensor(list(ways_mm(net).values()))
    late = torch.round(net.pulse.share(start[part] + along_mm) * _STEPS).long()
    pairs, row = torch.unique(torch.stack([waves.row, late]), dim=1, return_inverse=True)
    level = waves.level[pairs[0].cpu().numpy()]
    steps, of = np.unique(pairs[1].cpu().numpy(), return_inverse=True)
    groups = np.stack([wave_of_groups(net, vessel, frames, k / _STEPS) for k in steps])
    return RowWaves(row, np.einsum("rg,rgf->rf", level, groups[of]), level)
