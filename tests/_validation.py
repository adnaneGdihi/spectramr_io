"""What a simulated patient is checked against: published sizes, the place of its organs, and what a scan reads back.

One row of :data:`PEOPLE` for each anatomy and detail; ``test_validate_*.py`` runs every check on every row and every
pathology, a file to a region so that CI spreads them over its shards. The ranges are for a group of adults: wider than one
study, and there to catch an organ of the wrong size, not to test a mean.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

import numpy as np
import torch
from _twin_helpers import image, sequence
from scipy import ndimage
from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition, scan

__all__ = [
    "PEOPLE", "Organ", "Person", "cases", "check_disease", "check_organs", "check_scan", "fragments", "measured", "organs",
    "people", "volume",
]  # fmt: skip


@dataclass(frozen=True)
class Organ:
    """``labels`` that make up an organ, its volume in ml, in how many ``pieces`` it comes, and the ``side`` its centre lies on:
    signs of ``(x, y, z)``, x the patient's left, y the back, z the head, 0 where either will do."""

    labels: tuple[str, ...]
    ml: tuple[float, float]
    pieces: int = 1
    side: tuple[int, int, int] = (0, 0, 0)


@dataclass(frozen=True, eq=False)
class Person:
    """A volume of ``slices`` through an anatomy that holds its organs whole."""

    anatomy: str
    fov_mm: float
    reach_mm: float
    organs: dict[str, Organ] = field(default_factory=dict)
    details: tuple[str, ...] = ()
    slices: int = 41
    matrix: int = 128

    @property
    def slice_mm(self) -> float:
        return 2 * self.reach_mm / (self.slices - 1)

    @property
    def name(self) -> str:
        return "+".join((self.anatomy, *self.details))


#: The ranges are ASSUMPTIONS about adults unless the row names a source.
PEOPLE = (
    Person("brain", 224, 59, {
        "whole brain": Organ(
            ("cortical_grey", "white_matter", "deep_grey", "cerebellum_brainstem"), (950, 1600)
        ),
        "ventricles": Organ(("ventricle",), (7, 60), pieces=6),
    }),
    Person("knee", 160, 30, {
        "cartilage": Organ(("cartilage",), (6, 30)), "menisci": Organ(("meniscus",), (2, 8), pieces=2),
    }),
    Person("heart", 400, 150, {
        "lungs": Organ(("lung",), (3000, 6500), pieces=2), "myocardium": Organ(("myocardium",), (90, 260)),
    }),
    Person("abdomen", 420, 150, {
        "liver": Organ(("liver",), (1000, 2200), side=(-1, 0, 0)),
        "spleen": Organ(("spleen",), (80, 350), side=(1, 0, 0)),
        "kidneys": Organ(("renal_cortex", "renal_medulla"), (200, 450), pieces=2, side=(0, 1, 0)),
    }),
    Person("prostate", 420, 150, {
        "prostate": Organ(("prostate_peripheral", "prostate_transition"), (15, 90)),
        "bladder": Organ(("urine",), (40, 500), side=(0, 0, 1)),
    }),
    Person("breast", 420, 150, {"glands": Organ(("fibroglandular",), (40, 600), pieces=2, side=(0, -1, 0))}),
    Person("lumbar_spine", 340, 24, {
        "discs": Organ(("nucleus_pulposus", "annulus_fibrosus"), (50, 160), pieces=7),
    }, matrix=208),
    Person("neck", 200, 59, {"thyroid": Organ(("thyroid",), (8, 40), pieces=3)}),
    Person("shoulder", 220, 59, {"cuff": Organ(("tendon",), (8, 40))}),
    Person("fetus", 440, 150, {
        "placenta": Organ(("placenta",), (200, 1300)),
        "womb wall": Organ(("myometrium",), (300, 1200)),
    }),
)  # fmt: skip


#: A slice of it is two pools already, so it has no volume; ``test_patient_options.py`` checks it.
NO_VOLUME = ("fatty_liver",)


def people(*anatomies: str) -> list[Any]:
    """The rows of :data:`PEOPLE` of ``anatomies`` as parameters."""
    import pytest

    return [pytest.param(p, id=p.name) for p in PEOPLE if p.anatomy in anatomies]


def cases(*anatomies: str) -> list[Any]:
    """The patients of ``anatomies`` as ``(person, pathology, stage)`` parameters."""
    import pytest

    return [
        pytest.param(person, p, s, id="-".join(filter(None, (person.name, p, s))))
        for person in PEOPLE if person.anatomy in anatomies
        for a, p, s in pt.list_patients() if a == person.anatomy and p not in NO_VOLUME
    ]  # fmt: skip


@lru_cache(maxsize=4)
def volume(
    person: Person, pathology: str = "healthy", stage: str | None = None, seed: int = 1, **kw: Any
) -> tuple:
    """The layers of a patient, one label to a voxel."""
    spec = pt.PatientSpec(
        person.anatomy, pathology, seed, stage=stage, details=person.details, **kw
    )
    return render_volume(
        spec, matrix=person.matrix, fov_mm=person.fov_mm, slices=person.slices, slice_mm=person.slice_mm,
        field_t=3.0, oversample=1,
    )  # fmt: skip


def finest(person: Person, pathology: str, stage: str | None, seed: int = 1) -> tuple:
    """:func:`volume` on the coarsest grid that the pathology takes, at least that of ``person``."""
    try:
        return volume(person, pathology, stage, seed)
    except ValueError as refused:
        needs = re.search(r"at most ([0-9.]+) mm", str(refused))
        if needs is None:
            raise
    matrix = 2 * math.ceil(person.fov_mm / float(needs[1]) / 2)
    return volume(replace(person, matrix=matrix), pathology, stage, seed)


def check_organs(person: Person, seed: int) -> None:
    """Every organ has a human size, comes in its number of pieces and lies on its side of the body."""
    layers = volume(person, seed=seed)
    cell = (person.fov_mm / person.matrix) ** 2 * person.slice_mm / 1000
    for name, organ in person.organs.items():
        mask = organs(layers, organ.labels)
        assert organ.ml[0] <= mask.sum() * cell <= organ.ml[1], (
            f"{name}: {mask.sum() * cell:.0f} ml"
        )
        assert (loose := fragments(mask, organ.pieces)) < 0.03, (
            f"{name}: {loose:.1%} in further pieces"
        )
        z, y, x = np.array(ndimage.center_of_mass(mask)) - (np.array(mask.shape) - 1) / 2
        for axis, at, side in zip("xyz", (x, y, z), organ.side, strict=True):
            assert side == 0 or at * side > 0, (
                f"{name}: centre on the wrong side in {axis}, {at:.1f} cells"
            )
    inside = np.stack([m.labels.numpy() for m in layers]) > 0
    assert fragments(inside, 1 if person.anatomy != "knee" else 2) < 1e-3, (
        "parts float beside the body"
    )


def check_disease(person: Person, pathology: str, stage: str | None) -> None:
    """The maps are physical, the lesion is that of the disease, and the disease changes the patient."""
    layers = finest(person, pathology, stage)
    lesion, marked, changed = 0, 0, False
    healthy = (
        volume(replace_matrix(person, layers), "healthy") if pathology != "healthy" else layers
    )
    for m, before in zip(layers, healthy, strict=True):
        held = m.pd > 0
        for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
            assert torch.isfinite(getattr(m, name)).all(), name
        assert (m.t1_ms[held] >= m.t2_ms[held]).all() and (m.t2_ms[held] > 0).all()
        assert (m.pd <= 1.2).all() and (m.adc >= 0).all() and (m.adc < 4e-3).all()
        assert m.simulated and m.record["simulated"] == "SIMULATED"
        own = pt.disease_masks(m).get(pathology, m.lesion > 0)
        assert torch.equal(own, m.lesion > 0), "the labels of the disease are not its lesion"
        lesion += int((m.lesion > 0).sum())
        marked += int((own & held).sum())
        changed |= not torch.equal(m.labels, before.labels) or not torch.equal(
            m.t2_ms, before.t2_ms
        )
    whole = not pt.LESION_LABELS.get(pathology)
    assert (lesion == 0) == whole, f"{lesion} cells of lesion"
    assert changed == (pathology != "healthy")


def replace_matrix(person: Person, layers: tuple) -> Person:
    """The row of :data:`PEOPLE` itself where it has the grid of ``layers``, so that its volume is kept."""
    n = layers[0].labels.shape[0]
    return person if n == person.matrix else replace(person, matrix=n)


def check_scan(person: Person, pathology: str, stage: str | None) -> None:
    """Smoke and truth: a played pair of spin echoes gives back the T2 that the patient holds."""
    layers = finest(person, pathology, stage)
    middle = max(layers[1:-1], key=lambda m: float(m.lesion.sum()))
    n = middle.labels.shape[0]
    read = measured(middle, n)
    assert read, "no voxel lies within one tissue"
    for tissue, (got, held) in read.items():
        low, high = expected(held)
        assert low <= got <= high, f"{tissue}: T2 {got:.1f} ms read, {held:.1f} ms held"


def organs(layers: tuple, labels: tuple[str, ...]) -> np.ndarray:
    """Bool ``(z, y, x)`` of the cells with one of ``labels``."""
    of = [layers[0].label_names.index(n) for n in labels]
    return np.isin(torch.stack([m.labels for m in layers]).numpy(), of)


def fragments(mask: np.ndarray, pieces: int) -> float:
    """The share of ``mask`` outside its ``pieces`` largest connected parts."""
    parts, n = ndimage.label(mask, np.ones((3, 3, 3)))
    if n <= pieces:
        return 0.0
    sizes = np.sort(np.bincount(parts.ravel())[1:])[::-1]
    return float(sizes[pieces:].sum() / sizes.sum())


def measured(maps: Any, n: int = 128) -> dict[str, tuple[float, float]]:
    """``{tissue: (T2 read, T2 held)}`` in ms: two spin echoes without noise, and the decay between them, in voxels whose
    neighbours are all of the same tissue."""
    te = (15.0, 45.0)
    fov, thick = maps.fov_mm, maps.slice_mm
    seen = []
    for echo in te:
        seq = sequence(
            ny=n, nx=n, te_ms=echo, tr_ms=12000.0, fov_mm=fov, slice_mm=thick, dwell_us=10.0
        )
        out = scan(seq, maps, ScannerCondition(3.0, 1, coil_seed=0), noise_seed=None)
        k = torch.zeros_like(out.kspace).index_copy_(1, out.line_index, out.kspace)
        seen.append(abs((out.coil_maps.numpy().conj() * image(k.numpy())).sum(0)))
    labels = maps.labels.numpy()
    f = labels.shape[0] // n
    first = labels[::f, ::f]
    # A voxel of one tissue, two voxels deep inside it.
    same = (ndimage.maximum_filter(labels, 5 * f) == ndimage.minimum_filter(labels, 5 * f))[
        ::f, ::f
    ]
    same &= maps.pd.numpy()[::f, ::f] > 0.3
    out = {}
    for i in np.unique(first[same]):
        own = same & (first == i)
        if own.sum() >= 12:
            r2 = np.log(seen[0][own] / seen[1][own]) / (te[1] - te[0])
            held = float(np.median(maps.t2_ms.numpy()[::f, ::f][own]))
            out[maps.label_names[i]] = (1 / max(float(np.median(r2)), 1e-9), held)
    return out


def expected(t2: float, share: float = 0.05) -> tuple[float, float]:
    """The bounds of a T2 read from echoes 30 ms apart, wider for a long one, which hardly decays between them."""
    slack = share + 0.02 * t2 / 100
    return t2 * (1 - min(slack, 0.6)), t2 * (1 + slack) if math.isfinite(t2) else math.inf
