"""The womb by week: fluid, placenta, fetus and its organs have the published volumes they claim, and one scan shows them."""

from __future__ import annotations

from functools import cache

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.image_grid import centred_image
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition, scan
from spectramr_io.sequence_library import parsed_sequence

#: Seeds of about 25, 31 and 35 weeks (placenta behind and in front).
SEEDS = {9: (24, 26), 14: (29, 32), 1: (34, 36.1)}
CELL = 420 / 144


@cache
def womb(seed):
    spec = pt.PatientSpec("fetus", "healthy", seed, details=("fetal_organs",))
    stack = render_volume(spec, matrix=144, fov_mm=420.0, slices=140, slice_mm=2.5, offset=28, field_t=3.0,
                          oversample=1)  # fmt: skip
    return stack, torch.stack([m.labels for m in stack])


def ml(labels, names, *parts):
    return sum(float((labels == names.index(p)).sum()) for p in parts) * CELL**2 * 2.5e-3


def inside(labels, names):
    """Cells with the wall of the womb on both sides along x."""
    wall = (labels == names.index("myometrium")).int()
    return (wall.cummax(2)[0] > 0) & (wall.flip(2).cummax(2)[0].flip(2) > 0) & (wall == 0)


def published(weeks):
    """ml of the placenta (Leon 2018), of the fetus (Hadlock 1991 over Baker 1994) and of the fluid (Brace 1989)."""
    placenta = 8.3 - 13.3 * weeks + 1.6 * weeks**2 - 0.02 * weeks**3
    grams = 2.718281828 ** (0.578 + 0.332 * weeks - 0.00354 * weeks**2)
    return placenta, (grams - 120) / 1.031, 777.0


@pytest.mark.parametrize("seed", SEEDS)
def test_the_womb_holds_the_volumes_of_its_week(seed):
    stack, labels = womb(seed)
    record, names = stack[0].record, stack[0].label_names
    weeks, held = record["gestational_weeks"], record["womb_ml"]
    assert SEEDS[seed][0] <= weeks <= SEEDS[seed][1]
    placenta, fetus, fluid = published(weeks)
    drawn = ml(labels, names, "placenta"), ml(labels, names, "amniotic_fluid")
    assert drawn[0] == pytest.approx(placenta, rel=0.05)
    assert drawn[1] == pytest.approx(fluid, rel=0.12)
    whole = float(inside(labels, names).sum()) * CELL**2 * 2.5e-3
    assert whole - sum(drawn) == pytest.approx(fetus, rel=0.06)
    assert (held["placenta"], held["fetus"], held["amniotic_fluid"]) == pytest.approx(
        (placenta, fetus, fluid), rel=0.01
    )
    # Not cut by the ends of the stack.
    assert not (labels[[0, -1]] == names.index("myometrium")).any()


@pytest.mark.parametrize("seed", SEEDS)
def test_the_organs_have_the_volumes_of_their_week(seed):
    stack, labels = womb(seed)
    said, names = stack[0].record["fetal_organs_ml"], stack[0].label_names
    weeks = stack[0].record["gestational_weeks"]
    assert said["lungs"] == pytest.approx(21 * (94 / 21) ** ((weeks - 23) / 17), rel=1e-6)
    for organ, label in (
        ("lungs", "fetal_lung"),
        ("liver", "fetal_liver"),
        ("kidneys", "fetal_kidney"),
    ):
        assert ml(labels, names, label) == pytest.approx(said[organ], rel=0.05), organ


def test_the_placenta_thins_towards_its_edge():
    """A rim that ends in a wall as thick as the middle is no disc on the uterus."""
    stack, labels = womb(1)
    deep = (labels == stack[0].label_names.index("placenta")).sum(1).float() * CELL
    middle = deep[tuple(int(v.float().mean()) for v in (deep > 0).nonzero(as_tuple=True))]
    assert float(deep.max()) == pytest.approx(stack[0].record["placenta_thickness_mm"], abs=5)
    across = deep[int((deep > 0).nonzero()[:, 0].float().mean())]
    edge = across[across > 0][[0, -1]]
    assert float(edge.max()) < 0.6 * float(middle)


def test_breathing_moves_the_womb_and_keeps_its_volume():
    spec = pt.PatientSpec("fetus", "healthy", 1)
    out = []
    for breath in (0.0, 1.0):
        stack = render_volume(
            spec,
            matrix=96,
            fov_mm=420.0,
            slices=76,
            slice_mm=4.5,
            offset=12,
            field_t=1.5,
            phase=(breath, 0.0),
        )
        labels = torch.stack([m.labels for m in stack])
        out.append(labels == stack[0].label_names.index("placenta"))
    assert not torch.equal(*out)
    assert float(out[0].sum()) == pytest.approx(float(out[1].sum()), rel=0.03)


def test_a_scan_shows_the_fluid_brighter_than_the_placenta():
    maps = pt.render_patient(
        pt.PatientSpec("fetus", "healthy", 1), matrix=96, fov_mm=420.0, field_t=1.5, oversample=1
    )
    seq = parsed_sequence(
        "spin_echo",
        matrix=(96, 96),
        fov_mm=(420.0, 420.0),
        slice_mm=4.0,
        dwell_us=10.0,
        te_ms=90.0,
        tr_ms=4000.0,
    )
    got = scan(seq, maps, ScannerCondition(1.5, 1, coil_seed=None), noise_seed=None)
    image = centred_image(got.kspace)[0].abs()
    level = [
        float(image[maps.labels == maps.label_names.index(name)].median())
        for name in ("amniotic_fluid", "placenta")
    ]
    assert level[0] > 1.5 * level[1] > 0
