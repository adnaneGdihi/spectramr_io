"""What a simulated patient is checked against: published sizes, the place of its organs, and what a scan reads back.

One row of :data:`PEOPLE` for each anatomy and detail; ``test_validate_*.py`` runs every check on every row and every
pathology, a file to a region so that CI spreads them over its shards. The ranges are for a group of adults: wider than one
study, and there to catch an organ of the wrong size, not to test a mean.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import torch
from _twin_helpers import combined, sequence
from scipy import ndimage
from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition, scan


@dataclass(frozen=True)
class Organ:
    """``labels`` that make up an organ, its volume in ml, in how many ``pieces`` it comes, and the ``side`` its centre lies on:
    signs of ``(x, y, z)``, x the patient's left, y the back, z the head, 0 where either will do."""

    labels: tuple[str, ...]
    ml: tuple[float, float]
    pieces: int = 1
    side: tuple[int, int, int] = (0, 0, 0)


@dataclass(frozen=True)
class Person:
    """A volume of ``slices`` through an anatomy that holds its organs whole, in ``bodies`` separate parts."""

    anatomy: str
    fov_mm: float
    reach_mm: float
    organs: dict[str, Organ] = field(default_factory=dict, compare=False)
    details: tuple[str, ...] = ()
    slices: int = 41
    matrix: int = 128
    bodies: int = 1

    @property
    def slice_mm(self) -> float:
        return 2 * self.reach_mm / (self.slices - 1)

    @property
    def name(self) -> str:
        return "+".join((self.anatomy, *self.details))


_WOMB = {
    "placenta": Organ(("placenta",), (300, 710)),
    "fluid": Organ(("amniotic_fluid",), (600, 900), pieces=6),
    "womb wall": Organ(("myometrium",), (450, 1000)),
}
#: The ranges are ASSUMPTIONS about adults unless the row names a source.
PEOPLE = (
    Person("brain", 224, 59, {
        "whole brain": Organ(
            ("cortical_grey", "white_matter", "deep_grey", "cerebellum_brainstem"), (950, 1600)
        ),
        "ventricles": Organ(("ventricle",), (7, 60), pieces=6),
    }),
    # 10.3389/fnagi.2014.00264, 406 people of 75 years: about 400 ml of cortex, and below it the means of men and women with a third around.
    Person("brain", 224, 89, {
        "whole brain": Organ(
            ("cortical_grey", "white_matter", "deep_grey", "cerebellum_brainstem"), (950, 1400)
        ),
        "cortex": Organ(("cortical_grey",), (370, 600), pieces=4),
        "white matter": Organ(("white_matter",), (380, 600), pieces=60),
        "deep grey": Organ(("deep_grey",), (28, 50), pieces=4),
        "cerebellum and stem": Organ(("cerebellum_brainstem",), (110, 180), side=(0, 1, -1)),
        "ventricles": Organ(("ventricle",), (12, 70)),
        "eyes": Organ(("vitreous", "lens"), (8, 16), pieces=2, side=(0, -1, -1)),
    }, details=("true_shape",), slices=90, matrix=160),
    Person("knee", 160, 30, {
        "cartilage": Organ(("cartilage",), (6, 30)), "menisci": Organ(("meniscus",), (2, 8), pieces=2),
    }, bodies=2),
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
    Person("abdomen", 440, 156, {
        "liver": Organ(("liver",), (1100, 2000), side=(-1, 0, 1)),
        "spleen": Organ(("spleen",), (90, 260), side=(1, 1, 1)),
        "kidneys": Organ(("renal_cortex", "renal_medulla"), (190, 380), pieces=2, side=(0, 1, 0)),
        "pancreas": Organ(("pancreas",), (45, 120)),
        "gallbladder and duct": Organ(("bile",), (12, 60), side=(-1, -1, 0)),
        "lungs": Organ(("lung",), (1200, 3500), pieces=2, side=(0, 0, 1)),
        "vertebrae": Organ(("vertebral_marrow",), (150, 350), pieces=11, side=(0, 1, 0)),
    }, details=("true_shape",), slices=79, matrix=200),
    Person("prostate", 440, 156, {
        "prostate": Organ(("prostate_peripheral", "prostate_transition"), (15, 60)),
        "bladder": Organ(("urine",), (60, 400), side=(0, -1, 1)),
        "seminal vesicles": Organ(("seminal_vesicle",), (4, 16), pieces=2, side=(0, 1, 1)),
        "hip bones and femora": Organ(("bone", "marrow"), (600, 1700), pieces=6),
        "cartilage": Organ(("cartilage",), (15, 60), pieces=3),
    }, details=("true_shape",), slices=79, matrix=176, bodies=1),
    Person("female_pelvis", 440, 116, {
        "uterus": Organ(("myometrium", "junctional_zone", "endometrium", "cervix"), (30, 120)),
        "ovaries": Organ(("ovary",), (5, 24), pieces=2),
        "bladder": Organ(("urine",), (30, 300), side=(0, -1, -1)),
    }, slices=59, matrix=176),
    Person("breast", 420, 150, {"glands": Organ(("fibroglandular",), (40, 600), pieces=2, side=(0, -1, 0))}),
    Person("lumbar_spine", 340, 24, {
        "discs": Organ(("nucleus_pulposus", "annulus_fibrosus"), (50, 160), pieces=7),
    }, matrix=208),
    Person("lumbar_spine", 340, 24, {
        "discs": Organ(("nucleus_pulposus", "annulus_fibrosus"), (50, 170), pieces=10),
        "marrow": Organ(("vertebral_marrow",), (180, 420), pieces=60),
    }, details=("true_shape",), matrix=272),
    Person("neck", 200, 59, {"thyroid": Organ(("thyroid",), (8, 40), pieces=3)}),
    # Women and men at 8.2 ml, 10.1055/s-2004-825901; a healthy gland up to 25 ml, 10.1093/ejendo/lvaf108.
    Person("neck", 200, 59, {
        "thyroid": Organ(("thyroid",), (5, 25), side=(0, -1, 0)),
        "airway": Organ(("gas",), (15, 60), side=(0, -1, 0)),
    }, details=("true_shape",)),
    Person("shoulder", 220, 59, {"cuff": Organ(("tendon",), (8, 40))}),
    # 24 to 36 weeks. Placenta by week: 10.1007/s00247-018-4213-x. Fluid: 630 to 817 ml in 10.7863/jum.2011.30.11.1573. Fetal lungs:
    # 10.1097/00006250-199406000-00010. The wall of the womb is an assumption of 7 mm.
    Person("fetus", 440, 240, _WOMB, slices=97),
    Person("fetus", 440, 240, {
        **_WOMB, "fetal lungs": Organ(("fetal_lung",), (21, 72), pieces=2), "fetal kidneys": Organ(("fetal_kidney",), (5, 22), pieces=2),
    }, details=("fetal_organs",), slices=97),
    Person("thorax", 440, 150, {
        "lungs": Organ(("lung",), (2200, 5500), pieces=2), "myocardium": Organ(("myocardium",), (90, 260), side=(1, 0, 0)),
        "liver": Organ(("liver",), (400, 1600), side=(-1, 0, -1)), "spleen": Organ(("spleen",), (30, 350), side=(1, 1, -1)),
        "cord": Organ(("spinal_cord",), (5, 25), side=(0, 1, 0)),
    }, slices=81, matrix=192),  # coarser cells tear the walls of the atria, and thin vessels ring
    Person("hip", 400, 59, {
        # Layers of 1.3 mm on cells of 1 mm crumble at their edges.
        "cartilage": Organ(("cartilage",), (6, 40), pieces=8),
        "labrum": Organ(("meniscus",), (2, 16), pieces=2),
        "bladder": Organ(("urine",), (40, 200)),
    }, matrix=400),
)  # fmt: skip


#: A slice of it is two pools already, so it has no volume; ``test_patient_body.py`` checks it.
NO_VOLUME = ("fatty_liver",)


def people(*anatomies: str) -> list[Any]:
    """The rows of :data:`PEOPLE` of ``anatomies`` as parameters."""
    import pytest

    return [pytest.param(p, id=p.name) for p in PEOPLE if p.anatomy in anatomies]


def patients() -> list[tuple[Person, str, str | None]]:
    """``(person, pathology, stage)`` of every patient that has a volume."""
    return [
        (person, p, s)
        for person in PEOPLE for a, p, s in pt.list_patients() if a == person.anatomy and p not in NO_VOLUME
    ]  # fmt: skip


def cases(*anatomies: str) -> list[Any]:
    """The :func:`patients` of ``anatomies`` as parameters."""
    import pytest

    return [
        pytest.param(who, p, s, id="-".join(filter(None, (who.name, p, s))))
        for who, p, s in patients() if who.anatomy in anatomies
    ]  # fmt: skip


@lru_cache(maxsize=4)
def _render(person: Person, pathology: str, stage: str | None, seed: int, matrix: int) -> tuple:
    spec = pt.PatientSpec(person.anatomy, pathology, seed, stage=stage, details=person.details)
    return render_volume(
        spec, matrix=matrix, fov_mm=person.fov_mm, slices=person.slices, slice_mm=person.slice_mm, field_t=3.0,
        oversample=1,
    )  # fmt: skip


def volume(
    person: Person, pathology: str = "healthy", stage: str | None = None, seed: int = 1, matrix: int | None = None
) -> tuple:  # fmt: skip
    """The layers of a patient, one label to a voxel, on the grid of ``person`` or on ``matrix``; the last few are kept."""
    return _render(person, pathology, stage, seed, matrix or person.matrix)


def drawn(person: Person, pathology: str, stage: str | None) -> tuple:
    """:func:`volume` on the grid of ``person``, or on the coarsest one that a small lesion takes."""
    try:
        return volume(person, pathology, stage)
    except ValueError as refused:
        # The limit of a disease is known to the Rust table alone; its refusal is what a user has too.
        needs = re.search(r"needs a pixel of at most ([0-9.]+) mm", str(refused))
        if needs is None:
            raise
    return volume(
        person, pathology, stage, matrix=2 * math.ceil(person.fov_mm / float(needs[1]) / 2)
    )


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
    assert fragments(inside, person.bodies) < 1e-3, "parts float beside the body"


def check_disease(person: Person, pathology: str, stage: str | None) -> None:
    """The maps are physical, the lesion is that of the disease, and the disease changes the patient."""
    layers = drawn(person, pathology, stage)
    lesion, changed = 0, False
    healthy = volume(person, matrix=layers[0].labels.shape[0])
    for m, before in zip(layers, healthy, strict=True):
        held = m.pd > 0
        for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
            assert torch.isfinite(getattr(m, name)).all(), name
        assert (m.t2_ms[held] > 0).all(), "a T2 that is not positive"
        assert (m.t1_ms[held] >= m.t2_ms[held]).all(), "a T2 above its T1"
        assert (m.pd <= 1.2).all(), "more protons than water"
        assert (m.adc >= 0).all() and (m.adc < 4e-3).all(), "water diffuses slower than this"
        assert m.simulated and m.record["simulated"] == "SIMULATED"
        own = pt.disease_masks(m).get(pathology, m.lesion > 0)
        assert torch.equal(own, m.lesion > 0), "the labels of the disease are not its lesion"
        lesion += int((m.lesion > 0).sum())
        changed |= not torch.equal(m.labels, before.labels) or not torch.equal(
            m.t2_ms, before.t2_ms
        )
    whole = not pt.LESION_LABELS.get(pathology)
    assert (lesion == 0) == whole, f"{lesion} cells of lesion"
    assert changed == (pathology != "healthy"), "the disease leaves the patient as it was"


def check_scan(person: Person, pathology: str, stage: str | None) -> None:
    """Smoke and truth: a played pair of spin echoes gives back the T2 that the patient holds."""
    layers = drawn(person, pathology, stage)
    middle = max(layers[1:-1], key=lambda m: float(m.lesion.sum()))
    read = measured(middle)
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


def measured(maps: Any) -> dict[str, tuple[float, float]]:
    """``{tissue: (T2 read, T2 held)}`` in ms: two spin echoes without noise, and the decay between them, in voxels that lie two
    voxels deep in one tissue."""
    te = (15.0, 45.0)
    labels, t2 = maps.labels.numpy(), maps.t2_ms.numpy()
    n = len(labels)
    seen = []
    for echo in te:
        seq = sequence(
            ny=n, nx=n, te_ms=echo, tr_ms=12000.0, fov_mm=maps.fov_mm, slice_mm=maps.slice_mm, dwell_us=10.0
        )  # fmt: skip
        seen.append(
            combined(scan(seq, maps, ScannerCondition(3.0, 1, coil_seed=0), noise_seed=None))
        )
    same = ndimage.maximum_filter(labels, 5) == ndimage.minimum_filter(labels, 5)
    same &= maps.pd.numpy() > 0.3
    out = {}
    for i in np.unique(labels[same]):
        own = same & (labels == i)
        if own.sum() >= 12:
            r2 = np.log(seen[0][own] / seen[1][own]) / (te[1] - te[0])
            out[maps.label_names[i]] = (
                1 / max(float(np.median(r2)), 1e-9),
                float(np.median(t2[own])),
            )
    return out


def expected(t2: float) -> tuple[float, float]:
    """The bounds of a T2 read from echoes 30 ms apart, wider for a long one, which hardly decays between them."""
    slack = 0.05 + 0.02 * t2 / 100
    return t2 * (1 - min(slack, 0.6)), t2 * (1 + slack)
