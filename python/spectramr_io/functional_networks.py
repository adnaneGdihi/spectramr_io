"""Active regions on the cortical ribbon of a patient: networks of named places, grown along the grey
matter, and the draining veins at their surface.

A node of :data:`NETWORKS` is a place in the MNI space of its source. It is put at the same share of
the semi-axes of the patient's brain, an ASSUMPTION: the simulated head has no gyri of its own to
match, and it goes to the nearest cortex in the slices, of which the record says how far that is.
From there a region grows through grey matter alone, so it follows the folds of the ribbon and goes
on in the next slice, where a disc would jump a sulcus. SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.functional_layout import heights
from spectramr_io.functional_values import value
from spectramr_io.tissue_ops import tissue_mask

__all__ = [
    "NETWORKS",
    "OUTSIDE",
    "Node",
    "Veins",
    "along_ribbon",
    "draw_networks",
    "draw_veins",
    "nodes_of",
]


@dataclass(frozen=True)
class Node:
    """A place in MNI space, mm: right, anterior, superior."""

    name: str
    mni_mm: tuple[float, float, float]


#: ``default_mode``: the seeds listed in arXiv 1603.01077 after 10.1523/jneurosci.3189-09.2009.
#: ``motor`` and ``visual``: the peaks of finger tapping and of a checkerboard at 3 T in one person,
#: and for the right side of the checkerboard that at 0.55 T (arXiv 2611.17211).
NETWORKS: dict[str, tuple[Node, ...]] = {
    "default_mode": (
        Node("posterior_cingulate", (0.0, -53.0, 26.0)),
        Node("medial_prefrontal", (0.0, 52.0, -6.0)),
        Node("left_parietal", (-48.0, -62.0, 36.0)),
        Node("right_parietal", (46.0, -62.0, 32.0)),
    ),
    "motor": (
        Node("left_motor", (-34.0, -26.0, 47.0)),
        Node("right_motor", (42.0, -14.0, 53.0)),
    ),
    "visual": (
        Node("left_visual", (-11.0, -92.0, -7.0)),
        Node("right_visual", (6.0, -89.0, -8.0)),
    ),
}
#: Centre and semi-axes of the brain in MNI space, mm: ASSUMPTIONS.
_CENTRE, _AXES = (0.0, -17.0, 12.0), (70.0, 87.0, 68.0)
#: Standard deviation of a node between patients, mm, and of the radius of a region: ASSUMPTIONS.
_SCATTER_MM, _RADIUS_SPREAD = 4.0, 0.15
#: What becomes of a node that lies above or below the slices by more than half the reach of its region.
OUTSIDE = ("refuse", "drop", "move")


@dataclass(frozen=True)
class Veins:
    """The cells of a region at the pial surface that hold a draining vein. Their fall of R2* is
    ``ratio`` times that of the tissue, None for the published one of the field (``vein_ratio`` of
    ``functional_values``), and comes ``delay_s`` later (motor cortex to vein 1.3 s,
    10.1097/00001756-199806220-00010). ``share`` of the cells of a region: an ASSUMPTION.
    ``spin_echo`` is the ratio in a spin echo, which refocuses most of the field around a vein: it has no published
    value here, so it must be given. ``vessels`` names painted vessels or nets that drain the regions within
    ``reach_mm`` instead of such cells (``functional_drains``); ``share`` is then not used."""

    ratio: float | None = None
    delay_s: float = 1.3
    share: float = 0.1
    spin_echo: float | None = None
    vessels: tuple[str, ...] = ()
    reach_mm: float = 15.0

    def __post_init__(self) -> None:
        if self.ratio is not None and not (math.isfinite(self.ratio) and self.ratio >= 1):
            raise ValueError(f"Veins: ratio must be finite and at least 1, got {self.ratio}")
        if not (math.isfinite(self.delay_s) and self.delay_s >= 0) or not 0 < self.share < 1:
            raise ValueError(f"Veins: delay_s >= 0 and share in (0, 1), got {self}")
        if isinstance(self.vessels, str) or not (math.isfinite(self.reach_mm) and self.reach_mm > 0):
            raise ValueError(f"Veins: vessels is a tuple of names and reach_mm positive, got {self}")
        if self.spin_echo is not None and not (math.isfinite(self.spin_echo) and self.spin_echo >= 0):
            raise ValueError(f"Veins: spin_echo must be finite and not negative, got {self.spin_echo}")

    def at(self, field_t: float, refocused: bool = False) -> dict:
        """The ``ratio`` at ``field_t``, or in a spin echo if ``refocused``, its ``status`` and ``doi``."""
        if refocused and self.spin_echo is not None:
            return {"ratio": float(self.spin_echo), "status": "given", "doi": ()}
        if self.ratio is not None:
            return {"ratio": float(self.ratio), "status": "given", "doi": ()}
        found = value("vein_ratio", field_t)
        return {"ratio": found.value, "status": found.status, "doi": found.doi}


def nodes_of(names: Sequence[str]) -> list[tuple[int, Node]]:
    """``(network, node)`` of every node of the networks ``names``."""
    unknown = [n for n in names if n not in NETWORKS]
    if unknown or not names or len(set(names)) != len(names):
        raise ValueError(f"networks: {list(names)} must be distinct names of {sorted(NETWORKS)}")
    return [(i, node) for i, name in enumerate(names) for node in NETWORKS[name]]


def _places(maps: Sequence[Any]) -> tuple[Any, Any, Any]:
    """The cells of the slices, mm: right, anterior and up, ``(slice, h, w)`` each. Rows run from
    anterior to posterior."""
    import torch

    pd = maps[0].pd
    (h, w), (fy, fx) = pd.shape, maps[0].fov_mm
    y = -(torch.arange(h, device=pd.device) + 0.5 - h / 2) * (fy / h)
    x = (torch.arange(w, device=pd.device) + 0.5 - w / 2) * (fx / w)
    z = torch.tensor(heights(maps), device=pd.device, dtype=x.dtype)
    shape = (len(maps), h, w)
    return x.expand(shape), y[:, None].expand(shape), z[:, None, None].expand(shape)


def _axes(maps: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """``(centre, semi-axes)`` of the brain, mm: right, anterior and up."""
    import torch

    given = maps[0].record.get("pial_semi_axes_mm")
    if given is not None:
        return np.zeros(3), np.asarray(given, dtype=np.float64)
    # Of measured maps: how far their grey and white matter reaches in the plane.
    inside = torch.stack([tissue_mask(m, "cortical_grey", "white_matter") for m in maps]).any(0)
    x, y, _ = _places(maps[:1])
    ends = [(float(v[inside].min()), float(v[inside].max())) for v in (x[0], y[0])]
    half = [(b - a) / 2 for a, b in ends]
    centre = np.array([*((a + b) / 2 for a, b in ends), 0.0])
    return centre, np.array([*half, half[1] * _AXES[2] / _AXES[1]])


def _shifted(by: int) -> tuple[slice, slice]:
    """Where a step of ``by`` cells ends, and where it starts."""
    if not by:
        return slice(None), slice(None)
    return (slice(1, None), slice(-1)) if by > 0 else (slice(-1), slice(1, None))


def along_ribbon(
    free: Any, start: Any, step_mm: tuple[float, float, float], reach_mm: float
) -> Any:
    """``(region, slice, h, w)``: the length in mm of the shortest way through the cells ``free``
    ``(slice, h, w)`` from the cells where ``start`` ``(region, slice, h, w)`` is finite, which holds
    their own; infinite beyond ``reach_mm``. Steps go to the 8 neighbours in the plane and straight up
    or down, so a way between those directions is found up to 8 % too long."""
    import torch

    hz, hy, hx = step_mm
    slant, inf = math.hypot(hy, hx), float("inf")
    ways = [(0, 1, 0, hy), (0, 0, 1, hx), (0, 1, 1, slant), (0, 1, -1, slant)]
    if len(free) > 1:
        ways.append((1, 0, 0, hz))
    ways += [(-a, -b, -c, d) for a, b, c, d in ways]
    out = torch.where(free & (start <= reach_mm), start, inf)
    # No way within the reach takes more steps than this.
    for _ in range(math.ceil(reach_mm / min(step_mm[1:] if len(free) == 1 else step_mm))):
        new = out.clone()
        for *by, length in ways:
            to, of = zip(*map(_shifted, by), strict=True)
            new[:, *to] = torch.minimum(new[:, *to], out[:, *of] + length)
        out = torch.where(free & (new <= reach_mm), new, inf)
    return out


def _outside(
    maps: Sequence[Any], nodes: list, height: np.ndarray, allowed_mm: float, outside: str
) -> np.ndarray:
    """Which nodes lie more than ``allowed_mm`` above or below the slices, and are to be left out."""
    if outside not in OUTSIDE:
        raise ValueError(f"outside must be one of {list(OUTSIDE)}, got {outside!r}")
    z, half = heights(maps), 0.5 * float(maps[0].slice_mm)
    low, high = min(z) - half, max(z) + half
    gap = np.maximum(low - height, height - high)
    out = gap > allowed_mm
    if outside == "move":
        return np.zeros_like(out)
    if out.any() and (outside == "refuse" or out.all()):
        far = ", ".join(
            f"{node.name} at {h:.0f} mm"
            for (_, node), h, o in zip(nodes, height, out, strict=True)
            if o
        )
        raise ValueError(
            f"networks: the slices reach from {low:.0f} to {high:.0f} mm and do not hold {far}; take "
            f"slices that do, or outside='drop' (if one is left) or 'move'"
        )
    return out


def draw_networks(
    maps: Sequence[Any], free: Any, names: Sequence[str], radius_mm: float, seed: int,
    outside: str = "refuse",
) -> tuple[Any, list[dict]]:  # fmt: skip
    """Bool ``(region, slice, h, w)``, disjoint and within ``free``, of the networks ``names``, and
    for each region its name, its place and how far it was moved to reach cortex. ``outside`` is one of
    :data:`OUTSIDE`: ``drop`` leaves the region of a node outside the slices empty and says so in its
    place, ``move`` puts it in the slices all the same."""
    import torch

    nodes = nodes_of(names)
    if not bool(free.any()):
        raise ValueError("no cortical grey matter for the networks in these slices")
    g = torch.Generator().manual_seed(_native.derive_seed(int(seed), "network_places", []))
    z = torch.randn((len(nodes), 4), generator=g, dtype=torch.float64).clamp(-2, 2).numpy()
    centre, axes = _axes(maps)
    share = (np.array([n.mni_mm for _, n in nodes]) - _CENTRE) / _AXES
    want = centre + share * axes
    dropped = _outside(maps, nodes, want[:, 2], 0.5 * radius_mm, outside)
    want = want + _SCATTER_MM * z[:, :3]
    radii = radius_mm * (1.0 + _RADIUS_SPREAD * z[:, 3])
    cells = torch.stack(_places(maps))

    def on(v: Any) -> Any:
        return torch.as_tensor(v, device=free.device, dtype=cells.dtype)

    inf = float("inf")
    away = torch.linalg.vector_norm(cells[None] - on(want)[:, :, None, None, None], dim=1)
    off, nearest = torch.where(free, away, inf).flatten(1).min(1)
    seat = cells.flatten(1)[:, nearest].T
    plane = [f / n for f, n in zip(maps[0].fov_mm, free.shape[1:], strict=True)]
    start = torch.linalg.vector_norm(cells[None] - seat[:, :, None, None, None], dim=1)
    start = torch.where(start <= 1.5 * max(plane), start, inf)
    start[on(dropped).bool()] = inf
    length = along_ribbon(free, start, (float(maps[0].slice_mm), *plane), float(radii.max()))
    least, owner = (length / on(radii)[:, None, None, None]).min(0)
    index = torch.arange(len(nodes), device=free.device)[:, None, None, None]
    places = [
        {
            "network": names[i], "node": node.name, "mni_mm": node.mni_mm,
            "place_mm": place, "moved_mm": moved, "radius_mm": float(r),
        }
        if not gone
        else {"network": names[i], "node": node.name, "mni_mm": node.mni_mm, "dropped": True}
        for (i, node), place, moved, r, gone in zip(
            nodes, seat.tolist(), off.tolist(), radii, dropped, strict=True
        )
    ]  # fmt: skip
    return (owner == index) & (least <= 1.0), places


def draw_veins(maps: Sequence[Any], masks: Any, veins: Veins, seed: int) -> Any:
    """Bool ``(region, slice, h, w)``: of each region the ``share`` of its cells that hold a vein,
    those beside CSF first."""
    import torch

    wet = torch.stack([tissue_mask(m, "csf") for m in maps]).float()
    pial = torch.nn.functional.max_pool2d(wet[:, None], 3, 1, 1)[:, 0] > 0
    g = torch.Generator().manual_seed(_native.derive_seed(int(seed), "veins", []))
    rank = torch.rand(masks.shape[1:], generator=g, dtype=torch.float64).to(masks.device)
    rank = torch.where(masks, rank + (~pial), float("inf")).flatten(1)
    count = (veins.share * masks.flatten(1).sum(1)).round().long().clamp_min(1)
    place = rank.argsort(1).argsort(1)
    return (place < count[:, None]).reshape(masks.shape) & masks
