"""Operations on tissue maps of one slice ``(y, x)`` or of a stack of slices ``(z, y, x)``:
spacing, stacking, blurring, painting and the displacement of a growing mass."""

from __future__ import annotations

import math
from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import replace
from typing import Any

from spectramr_io.body_perfusion import AVASCULAR
from spectramr_io.measured_maps import table_value
from spectramr_io.tissue_maps import Slab, TissueMaps, refuse_tensor, slab, whole_thickness

__all__ = [
    "MAP_NAMES",
    "UNPERFUSED",
    "blur",
    "by_depth",
    "checked_amounts",
    "deepest_first",
    "displace",
    "fill",
    "opened",
    "present",
    "refuse_unknown",
    "require_values",
    "spacing",
    "stack",
    "tissue_mask",
    "values_of",
    "with_nuclei",
    "without_lesion",
]

#: The fields of ``TissueMaps`` that are tensors.
MAP_NAMES = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")
#: What ``brain_iron.with_iron`` calls the parts of the deep grey matter.
NUCLEI = ("globus_pallidus", "putamen", "caudate", "thalamus")
#: Taken to have no blood flow and to take up no contrast agent. An ASSUMPTION for fat, cartilage and meniscus, which have little,
#: and for blood outside its vessels, its remains and calcium.
UNPERFUSED = (
    "amniotic_fluid", "bile", "cartilage", "cartilage_damage", "cartilage_worn", "csf", "effusion", "fat", "fluid", "lens", "meniscus",
    "pericardial_effusion", "pleural_effusion", "urine", "ventricle", "vitreous",
    "haemorrhage_hyperacute", "haemorrhage_acute", "haemorrhage_early_subacute", "haemorrhage_late_subacute",
    "haemorrhage_chronic", "haemosiderin", "microbleed", "calcification", "plaque_calcium", *AVASCULAR,
)  # fmt: skip


def spacing(maps: TissueMaps) -> tuple[float, ...]:
    """Cell size in mm, ``(y, x)``, or ``(z, y, x)`` for a stack, whose ``slice_mm`` is the
    distance between its layers."""
    ny, nx = maps.pd.shape[-2:]
    plane = (maps.fov_mm[0] / ny, maps.fov_mm[1] / nx)
    return plane if maps.pd.ndim == 2 else (maps.slice_mm, *plane)


def stack(maps: Any, op: str) -> tuple[TissueMaps, Callable]:
    """``maps`` (one slice, a :class:`Slab`, or a sequence of equally spaced slices) as one
    ``TissueMaps`` with ``(z, y, x)`` tensors, and the function that gives it back its type:
    ``restore(volume, record_of)``, ``record_of`` mapping each slice's record to the new one.

    A slice is returned as it is. The spacing of a sequence is its ``slice_mm``; that of a Slab is
    its thickness over the number of layers.
    """
    import torch

    for m in maps if isinstance(maps, (tuple, list)) else (maps,):
        refuse_tensor(m, op)
    if isinstance(maps, TissueMaps) and not isinstance(maps, Slab):
        return maps, lambda out, record_of: replace(out, record=record_of(maps.record))
    thick = isinstance(maps, Slab)
    if thick and "pools" in maps.record:
        raise ValueError(f"{op}: this Slab holds pools of one slice, not slices; apply it last")
    if not thick and not isinstance(maps, (tuple, list)):
        raise TypeError(f"{op}: needs TissueMaps, a Slab or a sequence of slices")
    layers = maps.layers if thick else tuple(maps)
    if any(isinstance(m, Slab) for m in layers):
        raise ValueError(f"{op}: a sequence of Slabs is not supported")
    slab(layers)  # refuses layers that differ in shape, device, spacing or labels
    step = whole_thickness(maps, op) / len(layers) if thick else layers[0].slice_mm
    tensors = {n: torch.stack([getattr(m, n) for m in layers]) for n in MAP_NAMES}
    volume = replace(layers[0], slice_mm=step, b0_hz=None, **tensors)

    def restore(out: TissueMaps, record_of: Callable) -> Any:
        new = tuple(
            replace(
                layer,
                label_names=out.label_names,
                record=record_of(layer.record),
                **{n: getattr(out, n)[i] for n in MAP_NAMES},
            )
            for i, layer in enumerate(layers)
        )
        return slab(new) if thick else new

    return volume, restore


def refuse_several(maps: TissueMaps, op: str) -> None:
    """``op`` rewrites the one lesion of ``maps``: with several it would lose the others."""
    if "diseases" in maps.record:
        names = maps.record["pathology"]
        raise ValueError(f"{op}: the maps hold several diseases ({names}); give one disease")


def present(maps: TissueMaps, where: Any = None) -> list[str]:
    """The tissues of the cells ``where`` (by default those with signal), in the order of ``label_names``."""
    import torch

    cells = maps.labels[maps.pd > 0 if where is None else where]
    return [maps.label_names[i] for i in torch.unique(cells).tolist()]


def refuse_unknown(maps: TissueMaps, given: Mapping[str, Any] | None, op: str) -> None:
    """A ``ValueError`` in the name of ``op`` for a tissue of ``given`` that the maps do not know."""
    if lost := sorted(set(given or {}) - set(maps.label_names)):
        raise ValueError(f"{op}: no tissue {lost}; the maps know {list(maps.label_names)}")


def checked_amounts(
    tissue: str, concentrations: Mapping[str, Mapping[str, float]] | None, known: Mapping[str, Any], op: str, *, held: bool, own: Container[str],
) -> dict[str, float]:  # fmt: skip
    """The mM that ``concentrations`` ``{tissue: {name: mM}}`` gives ``tissue``, whose names are those of ``known``. A tissue that is neither given nor
    ``held``, an unknown name and an amount below 0 are refused in the name of ``op``. 0 mM of a name that
    is not among the tissue's ``own`` is none, and left out."""
    given = (concentrations or {}).get(tissue)
    if given is None and not held:
        raise ValueError(
            f"{op}: no metabolites are held for {tissue!r}; give {{{tissue!r}: {{name: mM}}}} with concentrations="
        )
    for name, mm in (given or {}).items():
        if name not in known:
            raise ValueError(f"{op}: unknown metabolite {name!r}; known: {sorted(known)}")
        if not (math.isfinite(mm) and mm >= 0):
            raise ValueError(f"{op}: {name} in {tissue} must be at least 0 mM, got {mm}")
    return {name: float(mm) for name, mm in (given or {}).items() if mm > 0 or name in own}


def tissue_mask(maps: TissueMaps, *names: str) -> Any:
    """Bool cells whose label is one of ``names``."""
    mask = maps.labels != maps.labels
    for i, name in enumerate(maps.label_names):
        if name in names:
            mask = mask | (maps.labels == i)
    return mask


def blur(mask: Any, sigma: Sequence[float]) -> Any:
    """Gaussian of ``sigma`` cells per axis, zero outside the grid."""
    import torch

    out = mask.float()
    for axis, s in enumerate(sigma):
        if s <= 0:
            continue
        r = max(1, math.ceil(3 * s))
        x = torch.arange(-r, r + 1, device=out.device, dtype=out.dtype)
        k = torch.exp(-(x**2) / (2 * s**2))
        k = k / k.sum()
        lines = out.movedim(axis, -1)
        smooth = torch.nn.functional.conv1d(
            lines.reshape(-1, 1, lines.shape[-1]), k.reshape(1, 1, -1), padding=r
        )
        out = smooth.reshape(lines.shape).movedim(-1, axis)
    return out


def by_depth(maps: TissueMaps, region: Any, around: Any) -> Any:
    """The order in which a lesion takes cells: 2 to 3 inside the bool ``region``, rising to its depth, 0 to 1 in
    the cells ``around`` it, nearest first, and -1 elsewhere."""
    import torch

    steps = spacing(maps)
    size = int(region.sum()) * math.prod(steps)
    # The radius of the disc or ball as large as the region.
    radius_mm = math.sqrt(size / math.pi) if len(steps) == 2 else (0.75 * size / math.pi) ** (1 / 3)
    deep = blur(region, [0.35 * radius_mm / h for h in steps])
    return torch.where(region, 2 + deep, torch.where(around & (deep > 0), deep, -1.0))


def deepest_first(order: Any) -> Any:
    """The flat indices of the cells that a lesion of :func:`by_depth` ``order`` can take, in that order."""
    return order.flatten().argsort(descending=True, stable=True)[: int((order > 0).sum())]


def with_nuclei[V](table: Mapping[str, V]) -> dict[str, V]:
    """``table`` with its row of ``deep_grey`` for each nucleus that ``brain_iron.with_iron`` names and that has none."""
    if "deep_grey" not in table:
        return dict(table)
    return {**dict.fromkeys(NUCLEI, table["deep_grey"]), **table}


def require_values(
    maps: TissueMaps, table: Mapping[str, Any], op: str, *, but: tuple[str, ...] = ()
) -> None:
    """Refuse ``maps`` with a tissue that ``table`` has no value for: it would silently count as 0. :data:`UNPERFUSED` and the
    tissues ``but`` may be missing."""
    if missing := sorted(set(present(maps)).difference(table, UNPERFUSED, but)):
        raise ValueError(
            f"{op} has no value for {missing}: give one for each, 0 where there is none"
        )


def fill(maps: TissueMaps, mask: Any, values: dict, label: str) -> TissueMaps:
    """``maps`` with the cells of ``mask`` replaced by ``values`` and named ``label``."""
    import torch

    names = maps.label_names if label in maps.label_names else (*maps.label_names, label)
    changes = {
        name: torch.where(mask, value, getattr(maps, name)).float()
        for name, value in values.items()
        if name != "adc" or maps.adc_known
    }
    labels = torch.where(mask, names.index(label), maps.labels).to(torch.uint8)
    return replace(maps, **changes, labels=labels, label_names=names)


def values_of(maps: TissueMaps, names: Sequence[str], table: str) -> dict:
    """Median values of the tissues ``names`` in ``maps``, or the 3 T table's of ``table``."""
    cells = tissue_mask(maps, *names)
    if bool(cells.any()):
        return {q: getattr(maps, q)[cells].median() for q in ("t1_ms", "t2_ms", "pd", "adc")}
    out = {q: table_value(table, q.removesuffix("_ms"), 3.0) for q in ("t1_ms", "t2_ms", "pd")}
    return out | {"adc": table_value(table, "adc", 3.0) * 1e-3}


def without_lesion(maps: TissueMaps) -> TissueMaps:
    """``maps`` with any lesion replaced by white matter, the tissue assumed to have been there."""
    old = maps.lesion >= 0.5
    if not bool(old.any()):
        return maps
    host = values_of(maps, ("white_matter",), "white_matter")
    out = fill(maps, old, host, "white_matter")
    return replace(out, lesion=out.lesion.masked_fill(old, 0.0))


def _from_centre(maps: TissueMaps, centre: Sequence[float]) -> list[Any]:
    """The distance of every cell from ``centre`` (cells) along each axis, mm."""
    import torch

    shape, out = maps.pd.shape, []
    for axis, (n, h) in enumerate(zip(shape, spacing(maps), strict=True)):
        view = [n if i == axis else 1 for i in range(len(shape))]
        out.append((torch.arange(n, device=maps.pd.device) - centre[axis]).reshape(view) * h)
    return out


def _room(r2: Any, added: float) -> Any:
    """What is left of the squared radius ``r2`` on a slice, or of its cube on a stack, without that of ``added``; 0 or less in the room
    that :func:`displace` makes."""
    if r2.ndim == 2:
        return r2 - added / math.pi
    return r2.sqrt() ** 3 - 3 * added / (4 * math.pi)


def opened(maps: TissueMaps, centre: Sequence[float], added: float) -> Any:
    """Bool cells of the disc or ball that :func:`displace` opens at ``centre``: no tissue came there, so its maps repeat the centre."""
    r2 = sum(o**2 for o in _from_centre(maps, centre))
    return (_room(r2, added) <= 0) & (added > 0)


def displace(maps: TissueMaps, centre: Sequence[float], added: float) -> TissueMaps:
    """The radial incompressible displacement that adds ``added`` at ``centre`` (cells): an area in
    mm^2 on a slice, a volume in mm^3 on a stack. Below 0 it is tissue lost there: what lies around closes in.

    Outside the added disc or ball its Jacobian is 1, so tissue keeps its area or volume. Skull and
    scalp stay; what is pushed into them is lost, the outer CSF first, and what is pulled away from them
    leaves CSF behind.
    """
    import torch

    if added == 0:
        return maps
    steps = spacing(maps)
    shape = maps.pd.shape
    offsets = _from_centre(maps, centre)
    r2 = sum(o**2 for o in offsets)
    floor, left = r2.clamp_min((steps[-2] / 2) ** 2), _room(r2, added).clamp_min(0)
    scale = (left / floor).sqrt() if len(shape) == 2 else left ** (1 / 3) / floor.sqrt()
    index = tuple(
        (c + o * scale / h).round().long().clamp(0, n - 1).expand(shape)
        for c, o, h, n in zip(centre, offsets, steps, shape, strict=True)
    )
    movable = ~tissue_mask(maps, "background", "fat", "bone", "cortical_bone", "other")
    moves = movable & movable[index]
    changes = {}
    for name in MAP_NAMES:
        value = getattr(maps, name)
        changes[name] = torch.where(moves, value[index], value)
    out = replace(maps, **changes)
    if added > 0:
        return out
    fluid = values_of(maps, ("csf", "ventricle"), "csf")
    return fill(out, movable & ~movable[index], fluid, "csf")
