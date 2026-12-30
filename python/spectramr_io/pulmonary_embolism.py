"""A clot in an artery of the lungs: a filling defect in the net, less blood through it, and less perfusion behind it. SIMULATED.

``embolised(pulmonary_net(record), "right", severity)`` gives a :class:`~spectramr_io.aorta_disease.DiseasedAorta` for :func:`paint_embolism`; its net
carries what the clot leaves, and :func:`perfusion_behind` the same shares as regions for ``lung_xenon``. ASSUMPTIONS: the clot fills 40 to 85 % of the
section over 60 mm, across the artery of the upper lobe, lies on one wall, and a lung conducts blood as the open share of its artery, while the output of the heart stays.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io.aorta_anatomy import LOBES, LUNG_SHARES, paint_in_chest
from spectramr_io.aorta_disease import DiseasedAorta, paint_wall
from spectramr_io.lung_regions import LungRegion
from spectramr_io.vessel_anatomy import _nearest
from spectramr_io.vessel_net import VesselNet
from spectramr_io.vessel_path import Path

__all__ = ["embolised", "paint_embolism", "perfusion_behind"]

#: Where the clot begins behind the fork, its length and the way over which it thins out, mm.
START_MM, LENGTH_MM, RAMP_MM = 18.0, 60.0, 10.0
SIDES = {"right": -1.0, "left": 1.0}


def embolised(net: VesselNet, side: str = "right", severity: float = 0.5) -> DiseasedAorta:
    """``net`` of ``aorta_anatomy.pulmonary_net`` with a clot in the artery of the lung on ``side`` at ``severity`` 0 to 1."""
    if side not in SIDES:
        raise ValueError(f"embolised: side must be one of {sorted(SIDES)}, got {side!r}")
    if not 0 <= severity <= 1:
        raise ValueError(f"embolised: severity must be in [0, 1], got {severity}")
    if set(net.parts) != {"pulmonary_trunk", *LUNG_SHARES, *LOBES}:
        raise ValueError(f"embolised: needs the net of pulmonary_net, got {sorted(net.parts)}")
    name, filled = f"pulmonary_{side}", 0.40 + 0.45 * severity
    path = net.parts[name]
    s, at, tangent = path.dense(1.0)
    ramp = np.clip(np.minimum(s - START_MM, START_MM + LENGTH_MM - s) / RAMP_MM, 0.0, 1.0)
    open_ = np.sqrt(1.0 - filled * ramp)
    # The lumen that is left lies on the upper wall, touching it.
    up = np.array([0.0, 0.0, 1.0]) - tangent[:, 2:] * tangent
    up /= np.maximum(np.linalg.norm(up, axis=1), 1e-6)[:, None]
    scale = path.scale_at(s)
    left = Path(at + (path.radius_mm * scale * (1.0 - open_))[:, None] * up, path.radius_mm, scale * open_)
    # The arteries of the lobes leave from the lumen that is left.
    lobes = [n for n, v in LOBES.items() if v[0] == name]
    moved = {
        n: replace(p, points_mm=np.vstack([_nearest(left, p.points_mm[0]), p.points_mm[1:]]))
        for n, p in net.parts.items() if n in lobes
    }  # fmt: skip
    shares = {n: v * (1.0 - filled if n in (name, *lobes) else 1.0) for n, v in net.outflow.items()}
    total = sum(shares.values())
    behind = {n.removeprefix("pulmonary_"): (1.0 - filled if n == name else 1.0) / total for n in LUNG_SHARES}
    said = {
        "disease": "pulmonary_embolism", "severity": float(severity), "side": side, "filled": filled,
        "from_mm": START_MM, "to_mm": START_MM + LENGTH_MM, "perfusion": behind, "status": "assumption",
    }  # fmt: skip
    sick = replace(net, parts={**net.parts, name: left, **moved}, outflow=shares)
    return DiseasedAorta(sick, outer=net, record=said)


def paint_embolism(layers: Any, sick: DiseasedAorta) -> tuple[Any, ...]:
    """``layers`` of a thorax with the net ``pulmonary_arteries`` of ``sick`` and its clot, which ``lesion`` marks."""
    return paint_wall(
        layers, sick, "pulmonary_arteries", lambda m, net: paint_in_chest(m, {"pulmonary_arteries": net}), "pulmonary_clot"
    )


def perfusion_behind(sick: DiseasedAorta) -> tuple[LungRegion, ...]:
    """The two lungs as regions whose ``blood`` is that of the net over that of a healthy one."""
    # A ball this large has a flat side at the midline.
    far = 2000.0
    return tuple(LungRegion((SIDES[n] * far, 0.0), far, blood=v) for n, v in sick.record["perfusion"].items())
