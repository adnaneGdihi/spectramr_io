"""Several diseases of one brain that develop at the same time. SIMULATED.

Each disease runs its own course on the maps without the others, so its places, sizes and times are those it has alone. For
each day the tissue is then pushed by the mass effect of every disease, a lesion is carried by the pushes of the
others and goes round the room they open, and where lesions overlap a solid one (a cavity, blood, the core and rim of a tumour) replaces what is under it and the changes of T1,
T2, PD and ADC of the others multiply, up to the values of CSF. The first disease keeps its place. The overlap is the
rule ``combined`` of :mod:`disease_interaction`, an ASSUMPTION. A push keeps the area, or the volume, of all tissue outside its lesion.
Runs on the device of the maps.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from spectramr_io.disease_interaction import SOLID, multiplied, named_rank
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.tissue_ops import displace, opened, tissue_mask, values_of, without_lesion

__all__ = ["held_by", "together"]

_VALUES = ("t1_ms", "t2_ms", "pd", "adc")
_FLUID = ("csf", "ventricle")


def held_by(maps: TissueMaps, kind: str, kinds: Sequence[str]) -> TissueMaps:
    """``maps`` with the lesion of the disease ``kind`` alone; the others give way to white matter. Refuses maps that hold a
    disease without a course."""
    from spectramr_io.patient_twin import LESION_LABELS

    listed = [d["pathology"] for d in maps.record.get("diseases", ())]
    if missing := sorted({n for n in listed if LESION_LABELS[n]} - set(kinds)):
        raise ValueError(
            f"course: the maps hold {missing}, which have no course; known {sorted(kinds)}"
        )
    record = {k: v for k, v in maps.record.items() if k != "diseases"}
    own = tissue_mask(maps, *LESION_LABELS[kind])
    # What the disease does not name stays with a patient of this one disease, such as a lesion of measured maps.
    if not listed and bool((maps.lesion >= 0.5).any()) and not bool(own.any()):
        return replace(without_lesion(maps), record=record)
    out = without_lesion(replace(maps, lesion=maps.lesion.masked_fill(own, 0.0)))
    return replace(out, lesion=maps.lesion * own, record=record)


def _pushed(maps: TissueMaps, pushes: Sequence[Any]) -> TissueMaps:
    for centre, added in pushes:
        maps = displace(maps, centre, added)
    return maps


def _layer(state: TissueMaps, host: TissueMaps) -> TissueMaps:
    """The change that ``state`` makes to ``host``, in the fields of ``host``: ratios of the values, and in ``ppm`` the label of a
    changed cell plus one. The labels stay those of the host, which say what may move."""
    import torch

    names = [
        host.label_names.index(n) if n in host.label_names else -1
        for n in state.label_names
    ]
    table = torch.tensor(names, device=host.pd.device)
    changed = table[state.labels.long()] != host.labels
    code = torch.where(changed, state.labels.float() + 1.0, 0.0)
    ratios = {
        q: torch.where(getattr(host, q) > 0, getattr(state, q) / getattr(host, q).clamp_min(1e-9), 1.0)
        for q in _VALUES
    }  # fmt: skip
    return replace(host, **ratios, ppm=code, lesion=state.lesion)


def _moved(layer: TissueMaps, pushes: Sequence[Any]) -> TissueMaps:
    out = layer
    for centre, added in pushes:
        out = displace(out, centre, added)
        # The room belongs to the disease that pushes; a lesion at its centre goes round it and keeps its size.
        room = opened(out, centre, added)
        ones = {q: getattr(out, q).masked_fill(room, 1.0) for q in _VALUES}
        out = replace(out, **ones, ppm=out.ppm.masked_fill(room, 0.0), lesion=out.lesion.masked_fill(room, 0.0))
    # Room that a shrinking lesion leaves at the skull is filled with CSF, which has no lesion.
    left = tissue_mask(out, "csf") & (out.ppm == 0) & (out.lesion == 0)
    return replace(out, **{q: getattr(out, q).masked_fill(left, 1.0) for q in _VALUES})


def _mix(
    host: TissueMaps, layers: list[TissueMaps], names: list[tuple[str, ...]]
) -> TissueMaps:
    import torch

    every = tuple(
        dict.fromkeys([*host.label_names, *(n for own in names for n in own)])
    )
    solid, rank = (
        torch.tensor(v, device=host.pd.device)
        for v in (
            [n in SOLID or n in _FLUID for n in every], [len(every) if n in _FLUID else named_rank(n) for n in every]
        )
    )  # fmt: skip
    marks = []
    for layer, own in zip(layers, names, strict=True):
        to = torch.tensor([-1, *(every.index(n) for n in own)], device=host.pd.device)
        marks.append(to[layer.ppm.long()])
    code = torch.stack(marks)
    weight = torch.where(code >= 0, rank[code.clamp_min(0)] + 1, 0)
    top = weight.argmax(0, keepdim=True)
    label = code.gather(0, top)[0]
    hard = (label >= 0) & solid[label.clamp_min(0)]
    fluid = values_of(host, _FLUID, "csf")
    changes = {}
    for q in _VALUES:
        ratio, base = torch.stack([getattr(m, q) for m in layers]), getattr(host, q)
        alone = base * ratio.gather(0, top)[0]
        most = torch.as_tensor(fluid[q]).to(base)
        changes[q] = torch.where(
            hard, alone, multiplied(base, ratio, most, base * ratio.amax(0), 0)
        ).float()
    labels = torch.where(label >= 0, label, host.labels.long()).to(torch.uint8)
    lesion = torch.stack([m.lesion for m in layers]).amax(0)
    return replace(host, **changes, labels=labels, label_names=every, lesion=lesion)


def together(
    maps: TissueMaps, parts: Mapping[str, list[TissueMaps]], notes: Sequence[dict]
) -> list[TissueMaps]:
    """The maps of each day from the ``parts``, the states of every kind alone on the same days, the first of which stays in its
    place."""
    healthy = without_lesion(maps)
    out = []
    for states in zip(*parts.values(), strict=True):
        own = [s.record["course"] for s in states]
        pushes = [n.get("pushes", []) for n in own]
        host, layers, alone = healthy, [], {}
        for k in reversed(range(len(pushes))):
            if (
                host is healthy
            ):  # the push of this disease alone, which its layer needs too
                alone[k] = _pushed(host, pushes[k])
                host = alone[k]
            else:
                host = _pushed(host, pushes[k])
        for k, state in enumerate(states):
            layer = _layer(
                state, alone[k] if k in alone else _pushed(healthy, pushes[k])
            )
            for before in reversed(pushes[:k]):
                layer = _moved(layer, before)
            layers.append(layer)
        mixed = _mix(host, layers, [s.label_names for s in states])
        listed = [{**note, **said} for note, said in zip(notes, own, strict=True)]
        note = {
            "kind": "+".join(parts),
            "diseases": listed,
            "overlap": "combined (assumption)",
        }
        out.append(replace(mixed, record={**maps.record, "course": note}))
    return out
