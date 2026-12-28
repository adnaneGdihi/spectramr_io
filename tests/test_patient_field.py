"""What goes with a patient who moves and what stays with the scanner: a pose against maps drawn moved.
SIMULATED."""

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import test_flow_pose as blood
from spectramr_io import patient_twin as pt
from spectramr_io import tissue_maps
from spectramr_io.growth_grid import sample_maps
from spectramr_io.lesion_insert import insert_lesion
from spectramr_io.patient_field import carry_b0
from spectramr_io.patient_susceptibility import patient_b0, volume_b0
from spectramr_io.patient_volume import render_volume
from spectramr_io.saturation_scan import acquire_cest, prepared
from spectramr_io.scanner_closed import scan_volume
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations
from spectramr_io.scanner_gradients import GradientNonlinearity
from spectramr_io.scanner_running import play_running
from spectramr_io.scanner_twin import ScannerCondition, object_coils, play, scan
from spectramr_io.scanner_volume import play_volume
from spectramr_io.sequence_library import parsed_sequence
from spectramr_io.tissue_dephasing import with_r2_prime
from spectramr_io.tissue_maps import fat_cells, slab, total_ppm
from spectramr_io.tissue_pools import tissue_pools
from test_saturation_motion import CEST, EPI

DEVICES = blood.DEVICES
N, NZ, FOV, SLICE = 32, 4, 256.0, 8.0
CELL = FOV / N / 2
#: Layers, rows and columns of the grid of cells by which the head moves.
STEP = (1, 2, -2)
SPEC = pt.PatientSpec("brain", "healthy", 3)
KW = {"matrix": (NZ, N, N), "slab_mm": NZ * SLICE, "noise_seed": None}
BEND = GradientNonlinearity(x={"x3-3xy2": 6.0, "xz": 3.0}, y={"xy": -4.0}, z={"z3": 5.0})
NAMES = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion", "b0_hz")


def head(device, field_t=3.0):
    """Four layers of a head, the outer ones empty so that nothing leaves the stack, and its field."""
    at = {"matrix": N, "fov_mm": FOV, "slices": NZ, "slice_mm": SLICE, "field_t": field_t}
    layers = render_volume(SPEC, **at, device=device)
    empty = lambda m: replace(m, pd=torch.zeros_like(m.pd))  # noqa: E731
    layers = [empty(layers[0]), *layers[1:-1], empty(layers[-1])]
    return layers, volume_b0(SPEC, **at, device=device)


def rolled(layers, step=STEP):
    names = [n for n in NAMES if getattr(layers[0], n) is not None]
    of = {n: torch.stack([getattr(m, n) for m in layers]).roll(step, (0, 1, 2)) for n in names}
    return [
        replace(m, **{n: v[i].contiguous() for n, v in of.items()}) for i, m in enumerate(layers)
    ]


def relative(a, b):
    return float((a - b).norm() / b.norm())


def scene(device, case):
    """``(scanner, errors)`` with everything that stays, one thing of it at a time."""
    line = torch.linspace(-1, 1, 2 * N, device=device)
    shape = (NZ, 2 * N, 2 * N)
    shade = (1 + 0.2 * line - 0.15 * line[:, None] ** 2).expand(shape).contiguous()
    seeded = object_coils(ScannerCondition(3.0, 2, coil_seed=2), head(device)[0][1], (N, N))
    coils = seeded if case == "coils" else torch.ones_like(seeded)
    layered = coils[:, None].expand(-1, *shape).contiguous()
    b0 = 60.0 * (shade - 1.0) if case == "b0" else 0.0
    scanner = ScannerCondition(
        0.064 if case == "concomitant" else 3.0, 2, coil_seed=None, coil_maps=layered, b0_hz=b0,
        b1_scale=shade if case == "b1" else 1.0, concomitant=case == "concomitant", b0_axis="y",
    )  # fmt: skip
    return scanner, {"gradient_nonlinearity": BEND} if case == "bend" else {}


def spoiled(**kw):
    args = {"tr_ms": 60.0, "te_ms": 12.0, "flip_deg": 20.0, "dummies": 300}
    return parsed_sequence("gradient_echo", matrix=(N, N), fov_mm=(FOV, FOV), **args | kw)


SCANS = {
    "closed": lambda *a: scan_volume(*a, ideal_spoiling=True, **KW).signal,
    "cells": lambda *a: play_volume(*a, min_amplitude=1e-3, **KW).signal,
    "tissues": lambda *a: play_volume(*a, min_amplitude=1e-3, method="tissues", **KW).signal,
}


def posed(seq, step=STEP):
    n = excitations(seq)
    where = [step[2] * CELL, step[1] * CELL, step[0] * SLICE]
    return Motion(np.tile(where, (n, 1)), np.zeros((n, 3)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["b0", "b1", "coils", "bend", "concomitant"])
@pytest.mark.parametrize("scan", SCANS)
def test_what_is_of_the_scanner_stays_with_it(scan, case, device):
    if scan == "tissues" and case in ("b1", "bend", "concomitant"):
        pytest.skip("refused by name there")
    scanner, more = scene(device, case)
    layers, seq = head(device, scanner.field_t)[0], spoiled(partitions=NZ, slice_mm=NZ * SLICE)
    run = lambda maps, errors: SCANS[scan](seq, maps, replace(scanner, errors=errors))  # noqa: E731
    got = run(layers, ScannerErrors(motion=posed(seq), **more))
    want = run(rolled(layers), ScannerErrors(**more))
    even = (
        SCANS[scan](seq, rolled(layers), scene(device, "none")[0])
        if case != "concomitant"
        else 0.0 * want
    )
    assert relative(got, want) < 3e-3
    assert relative(even, want) > 0.02, "the field does something here"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scan", SCANS)
def test_the_field_a_patient_carries_goes_along(scan, device):
    (layers, b0), seq = head(device), spoiled(partitions=NZ, slice_mm=NZ * SLICE)
    scanner = scene(device, "none")[0]
    carrying = carry_b0(layers, b0)
    moving = ScannerErrors(motion=posed(seq))
    run = lambda maps, s: SCANS[scan](seq, maps, s)  # noqa: E731
    got = run(carrying, replace(scanner, errors=moving))
    assert relative(got, run(rolled(carrying), scanner)) < 3e-3
    # At rest it is the b0_hz of a scanner; in a patient that moves it is not.
    fixed = replace(scanner, b0_hz=b0)
    assert relative(run(carrying, scanner), run(layers, fixed)) < 3e-3
    assert relative(run(layers, replace(fixed, errors=moving)), got) > 0.1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scan", [scan_volume, play_volume])
def test_it_goes_along_with_flowing_blood(scan, device):
    layers, seq = blood.stack(device), blood.sequence("phase_contrast")
    flow, scanner = blood.flow_of(layers), blood.uniform(layers[0])
    line = torch.linspace(-60.0, 90.0, 2 * blood.N, device=device)
    layers = carry_b0(layers, line.expand(len(line), -1))
    more = {"ideal_spoiling": True} if scan is scan_volume else {"min_amplitude": 1e-5}
    kw = blood.KW | more | {"lines": list(range(0, blood.NZ * blood.N, 5))}
    pose = blood.moved(seq, (0, 0, 90.0), (-blood.VOXEL, 0.0, 0.0))
    got = [
        scan(seq, layers, replace(scanner, errors=pose), flow=f, **kw).signal for f in (None, flow)
    ]
    maps, turned = blood.turned(layers, flow)
    maps = [replace(m, b0_hz=torch.rot90(m.b0_hz, -1, (-2, -1)).contiguous()) for m in maps]
    want = [scan(seq, maps, scanner, flow=f, **kw).signal for f in (None, turned)]
    assert relative(got[0], want[0]) < 1e-3
    assert relative(got[1] - got[0], want[1] - want[0]) < 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_it_goes_along_with_a_saturated_head(device):
    layers, b0 = head(device)
    scanner = replace(scene(device, "none")[0], coil_maps=None, coil_seed=None)
    maps = carry_b0(layers[1], b0[1])
    pools, poses = tissue_pools(maps), [[0.0] * 3, [STEP[2] * CELL, STEP[1] * CELL, 0.0]]
    images = [(3.5, 1.5)] * 2
    kw = {"tr_ms": 5000.0, "flip_deg": 60.0, "steady": True, "poses": poses}
    still, moved = prepared(maps, pools, scanner, CEST, images, **kw)
    assert torch.equal(still, moved)
    fixed = prepared(layers[1], pools, replace(scanner, b0_hz=b0[1]), CEST, images, **kw)
    assert (fixed[0] - fixed[1]).abs().max() > 0.02
    # Image by image: the second one starts from what the first one left.
    x = [
        acquire_cest(
            maps, pools, scanner, train=CEST, offsets_ppm=[3.5, 3.5], readout=EPI, noise_seed=None, poses=p
        ).kspace[1, 0]
        for p in (None, poses)
    ]  # fmt: skip
    rest, there = (torch.fft.ifft2(torch.fft.ifftshift(k)).abs() for k in x)
    back = there.roll((-STEP[1] // 2, -STEP[2] // 2), (0, 1))
    assert (back - rest).abs().max() < 2e-3 * rest.max()


#: Hz at 3 T, as large as the shift of fat and beyond it, both ways.
PLANTED = [-600.0, -434.0, 434.0, 600.0]


def fatty(device):
    """The water and the fat of an abdomen with a fatty liver."""
    spec = pt.PatientSpec("abdomen", "fatty_liver", 1)
    return pt.render_patient(spec, matrix=N, fov_mm=400.0, field_t=3.0, device=device).layers


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("hz", PLANTED)
def test_a_field_changes_no_decision_about_a_tissue(hz, device):
    liver = 0
    for maps in fatty(device):
        there = carry_b0(maps, torch.full_like(maps.ppm, hz))
        assert torch.equal(there.ppm, maps.ppm) and torch.equal(fat_cells(there), fat_cells(maps))
        was, now = tissue_pools(maps), tissue_pools(there)
        assert torch.equal(was.values, now.values) and was.record == now.record
        assert with_r2_prime(maps).r2_prime == with_r2_prime(there).r2_prime
        sick = maps.labels == maps.label_names.index("fatty_liver")
        liver += int((sick & fat_cells(maps)).sum())
        for of in (
            lambda m: insert_lesion(m, sick, kind="stroke_acute"),
            lambda m: sample_maps(m, (N, N), oversample=1),
        ):
            a, b = of(maps), of(there)
            assert all(torch.equal(getattr(a, n), getattr(b, n)) for n in NAMES[:-1])
            assert (b.b0_hz - hz).abs().max() < 1e-3
    assert liver > 20, "a fatty liver has cells of fat"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("hz", PLANTED)
def test_every_scan_suppresses_fat_by_its_own_shift(hz, device):
    layers = fatty(device)
    maps = layers[0]
    field = torch.full_like(maps.ppm, hz)
    scanner = replace(scene(device, "none")[0], coil_maps=None, coil_seed=1)
    scanner = replace(scanner, errors=ScannerErrors(fat_suppression=1.0))
    without = lambda m: replace(m, pd=torch.where(fat_cells(m), 0.0, m.pd))  # noqa: E731
    flat = {"matrix": (N, N), "fov_mm": (400.0, 400.0), "slice_mm": float(maps.slice_mm)}
    seq = parsed_sequence(
        "gradient_echo", tr_ms=60.0, te_ms=12.0, flip_deg=20.0, dummies=300, **flat
    )
    fast = parsed_sequence("balanced_ssfp", tr_ms=6.0, flip_deg=50.0, dummies=10, **flat)
    echo = parsed_sequence("spin_echo", tr_ms=500.0, te_ms=20.0, dwell_us=10.0, **flat)
    grid = {"matrix": (N, N), "noise_seed": None}
    runs = {
        "scan": lambda m, s: scan(echo, m, s, noise_seed=None).kspace,
        "play": lambda m, s: play(seq, m, s, **grid).signal,
        "tissues": lambda m, s: play(seq, m, s, method="tissues", **grid).signal,
        "running": lambda m, s: play_running(fast, [m], s, matrix=(N, N)).signal,
        "slab": lambda m, s: scan(echo, m, s, noise_seed=None).kspace,
    }
    for name, run in runs.items():
        this = slab(layers) if name == "slab" else maps
        gone = slab([without(m) for m in layers]) if name == "slab" else without(maps)
        got = run(carry_b0(this, field), scanner)
        want = run(gone, replace(scanner, errors=None, b0_hz=field))
        assert relative(got, want) < 1e-4, name
        with_fat = run(this, replace(scanner, errors=None, b0_hz=field))
        assert relative(with_fat, want) > 0.05, f"{name}: there is fat to see"


def compares_ppm(source):
    """Lines that compare a chemical shift, which is to decide what a cell is."""
    named = lambda n: (  # noqa: E731
        (isinstance(n, ast.Attribute) and n.attr == "ppm")
        or (isinstance(n, ast.Constant) and n.value == "ppm")
        or (isinstance(n, ast.Name) and n.id == "ppm")
    )
    tests = (n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Compare))
    return [
        t.lineno
        for t in tests
        if isinstance(t.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
        and any(named(n) for side in (t.left, *t.comparators) for n in ast.walk(side))
    ]


def test_one_function_decides_what_is_fat():
    for planted in ("maps.ppm < -1", "-1 > m.ppm.abs()", 'maps["ppm"] <= cut', "0 < ppm"):
        assert compares_ppm(planted), planted
    found = {}
    for path in sorted(Path(tissue_maps.__file__).parent.glob("*.py")):
        if lines := compares_ppm(path.read_text()):
            found[path.name] = len(lines)
    assert found.pop("tissue_maps.py") == 1
    assert not found, "use tissue_maps.fat_cells"


def test_a_slab_and_a_number_and_a_wrong_shape():
    layers, b0 = head("cpu")
    thick = carry_b0(slab(layers), b0)
    each = carry_b0(layers, b0)
    assert all(torch.equal(a.b0_hz, b.b0_hz) for a, b in zip(thick.layers, each, strict=True))
    assert torch.equal(thick.b0_hz, slab(each).b0_hz) and torch.equal(thick.pd, slab(layers).pd)
    one = carry_b0(carry_b0(layers[1], 5.0), 42.577 * 3.0)
    torch.testing.assert_close(total_ppm(one), layers[1].ppm + 1.0)
    with pytest.raises(ValueError, match="some layers have a b0_hz"):
        slab([layers[0], each[1]])
    with pytest.raises(ValueError, match="fields for"):
        carry_b0(layers, b0[:2])
    with pytest.raises(ValueError, match="must be a number or of shape"):
        carry_b0(layers[1], b0[1, :5])


@pytest.mark.parametrize("device", DEVICES)
def test_a_breath_does_not_shim_again(device):
    spec, low, high = pt.PatientSpec("abdomen", "healthy", 1), (0.0, 0.0), (1.0, 0.0)
    at = {"matrix": N, "fov_mm": 400.0, "field_t": 3.0, "device": device}
    stack = {"slices": 3, "slice_mm": 5.0}
    for make, more in ((patient_b0, {}), (volume_b0, stack)):
        of = lambda **kw: make(spec, **at, **more, **kw)  # noqa: E731
        tissue, shim = of(parts=True)
        assert torch.equal(tissue + shim, of())
        moved, same = of(phase=high, shim_phase=low, parts=True)
        assert torch.equal(same, shim) and not torch.equal(moved, tissue)
        assert not torch.equal(of(phase=high, parts=True)[1], shim)
        assert torch.equal(moved, of(phase=high, parts=True)[0])
        assert torch.equal(of(shim_phase=low), of())
