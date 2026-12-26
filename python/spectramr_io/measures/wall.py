"""Wall thickness of the left ventricle in the segments of the American Heart Association.

Segments 1 to 16 of Cerqueira et al. (Circulation 105, 2002); the apical cap, segment 17, has no
thickness in a short-axis stack. In each sector about the cavity's centre the cavity and the wall
are taken as sectors of two circles: the thickness is the difference of the radii that hold the
cavity's area and the cavity's plus the wall's.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from spectramr_io.measures.organ import check_labels

__all__ = ["SEGMENTS", "wall_thickness"]

SEGMENTS = (
    "basal anterior", "basal anteroseptal", "basal inferoseptal", "basal inferior",
    "basal inferolateral", "basal anterolateral", "mid anterior", "mid anteroseptal",
    "mid inferoseptal", "mid inferior", "mid inferolateral", "mid anterolateral",
    "apical anterior", "apical septal", "apical inferior", "apical lateral",
)  # fmt: skip
#: For basal, mid and apical: first segment, sectors and the angle where its first sector starts.
_LEVELS = ((1, 6, 60.0), (7, 6, 60.0), (13, 4, 45.0))


def wall_thickness(
    labels: Any, affine: Any, *, blood: int, myocardium: int, right_blood: int, base: str
) -> dict[int, float]:
    """The thickness in mm of each of the 16 segments of one frame ``labels (X, Y, Z)``, a
    short-axis stack with slices along Z.

    ``base`` says which end of Z is the base of the heart: ``"first"`` or ``"last"``. The septum is
    the side that faces the ``right_blood`` label; going round from the base to apex direction by
    the right-hand rule gives the order of the segments. The slices that hold both cavity and wall
    are split in three, base to apex, and a segment is the mean over the slices of its third; a
    segment with no cavity or wall in any of them is NaN.
    """
    import torch

    m = check_labels(labels, affine, 3)
    if base not in ("first", "last"):
        raise ValueError(f"base must be 'first' or 'last', got {base!r}")
    edges = m[:3, :3]
    normal = np.cross(edges[:, 0], edges[:, 1])
    normal /= np.linalg.norm(normal)
    if (normal @ edges[:, 2] < 0) == (base == "first"):
        normal = -normal  # from base to apex
    cavity, wall, right = (labels == v for v in (blood, myocardium, right_blood))
    both = (cavity.any(0).any(0) & wall.any(0).any(0)).nonzero()[:, 0].tolist()
    if len(both) < 3:
        raise ValueError(f"need 3 slices with both cavity and wall, got {len(both)}")
    if not bool(right.any()):
        raise ValueError(f"label {right_blood} is not in the map")
    if base == "last":
        both = both[::-1]
    device = labels.device
    plane = torch.as_tensor(edges[:, :2], device=device)
    n = torch.as_tensor(normal, device=device)

    def offsets(mask: Any, centre: Any) -> Any:
        """In-plane mm from ``centre`` (index units) of the voxels of a slice ``mask``."""
        out = (mask.nonzero().double() - centre) @ plane.T
        return out - (out @ n)[:, None] * n

    centres = {z: cavity[..., z].nonzero().double().mean(0) for z in both}
    towards = {
        z: offsets(right[..., z], centres[z]).mean(0) for z in both if bool(right[..., z].any())
    }
    if not towards:
        raise ValueError("the right ventricle is in none of the slices of the left")
    septum = torch.stack(list(towards.values())).mean(0)
    pixel = float(np.linalg.norm(np.cross(edges[:, 0], edges[:, 1])))

    found: dict[int, list[float]] = {i: [] for i in range(1, 17)}
    for (first, count, start), slices in zip(_LEVELS, np.array_split(both, 3), strict=True):
        for z in slices.tolist():
            u = towards.get(z, septum)
            u = u / u.norm()
            v = torch.linalg.cross(n, u)
            areas = []
            for mask in (cavity[..., z], wall[..., z]):
                at = offsets(mask, centres[z])
                # 180 degrees points at the septum, 90 is the anterior wall.
                angle = (torch.atan2(at @ v, at @ u) * (180 / math.pi) + 180 - start) % 360
                sector = (angle / (360 / count)).long().clamp(max=count - 1)
                areas.append(torch.bincount(sector, minlength=count).double() * pixel)
            inner, ring = (a.cpu().numpy() for a in areas)
            radius = count / math.pi  # r^2 = 2 A / angle, angle = 2 pi / count
            thick = np.sqrt(radius * (inner + ring)) - np.sqrt(radius * inner)
            for k in range(count):
                if inner[k] and ring[k]:
                    found[first + k].append(float(thick[k]))
    return {k: float(np.mean(v)) if v else math.nan for k, v in found.items()}
