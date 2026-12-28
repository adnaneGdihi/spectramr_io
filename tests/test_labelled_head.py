"""A caller's label volume as a patient: a round trip through the twin's own labels, the operations that take it,
and the field of its air."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.labelled_head import maps_b0, patient_from_labels
from spectramr_io.patient_field import carry_b0
from spectramr_io.patient_susceptibility import volume_b0
from spectramr_io.patient_volume import render_volume

SPACING = (4.0, 3.5, 3.5)


def drawn(details=(), pathology="healthy", **kw):
    spec = pt.PatientSpec("brain", pathology, 5, tissue_cv=0.0, details=details)
    how: dict[str, Any] = {
        "matrix": 64,
        "fov_mm": 224,
        "slices": 28,
        "slice_mm": 4.0,
        "field_t": 3.0,
        "oversample": 1,
    }
    return render_volume(spec, **{**how, **kw})


def codes(stack):
    """The labels of ``stack`` under numbers of the caller's own, and their names."""
    known = stack[0].label_names
    labels = torch.stack([m.labels for m in stack]).long()
    here = torch.unique(labels).tolist()
    return labels * 7 + 100, {i * 7 + 100: known[i] for i in here}


def test_labels_of_the_twin_come_back_as_the_twin():
    stack = drawn()
    labels, names = codes(stack)
    got = patient_from_labels(labels, names, spacing_mm=SPACING, field_t=3.0)
    assert len(got) == 28 and got[0].slice_mm == 4.0 and got[0].adc_known
    assert got[14].record["simulated"] == "SIMULATED" and got[14].record["volume"]["index"] == 14
    shapes = got[0].pd.shape
    off = [(n - 64) for n in shapes]
    # The brain is moved to the middle: the same number of cells of each tissue, the same values.
    assert min(off) >= 0
    for name in ("white_matter", "csf", "fat", "cortical_grey"):
        ours = torch.stack([m.labels == m.label_names.index(name) for m in got])
        theirs = torch.stack([m.labels == m.label_names.index(name) for m in stack])
        assert int(ours.sum()) == int(theirs.sum())
        for q, close in (("t1_ms", 0.01), ("t2_ms", 0.01), ("pd", 0.01)):
            a = torch.stack([getattr(m, q) for m in got])[ours].median()
            b = torch.stack([getattr(m, q) for m in stack])[theirs].median()
            assert float(a) == pytest.approx(float(b), rel=close), (name, q)
    semi, want = got[0].record["pial_semi_axes_mm"], stack[0].record["pial_semi_axes_mm"]
    # The stack ends below the top of the brain.
    assert semi[:2] == pytest.approx(want[:2], abs=5.0)


def test_the_axes_are_turned_to_those_of_the_twin():
    stack = drawn()
    labels, names = codes(stack)
    want = patient_from_labels(labels, names, spacing_mm=SPACING, field_t=3.0)
    # As NIfTI in RAS order often is: x to the left's far side, y to the front, z up.
    turned = labels.permute(2, 1, 0).flip(0, 1)
    got = patient_from_labels(turned, names, spacing_mm=(3.5, 3.5, 4.0), field_t=3.0, axes="RAS")
    assert len(got) == len(want)
    for a, b in zip(got, want, strict=True):
        assert abs(a.pd.shape[0] - b.pd.shape[0]) <= 2
    volume = [int(sum(int((m.labels == 6).sum()) for m in s)) for s in (got, want)]
    assert volume[0] == volume[1]
    # An asymmetric mark lands on the same side.
    marked = labels.clone()
    marked[14, 30:34, 45:50] = 9
    names[9] = "tumour_core"
    one = patient_from_labels(marked, names, spacing_mm=SPACING, field_t=3.0)
    other = patient_from_labels(
        marked.permute(2, 1, 0).flip(0, 1),
        names,
        spacing_mm=(3.5, 3.5, 4.0),
        field_t=3.0,
        axes="RAS",
    )

    def place(stack):
        z, y, x = torch.stack([m.lesion for m in stack]).nonzero().float().mean(0).tolist()
        return z, y - stack[0].pd.shape[0] / 2, x - stack[0].pd.shape[1] / 2

    assert place(one) == pytest.approx(place(other), abs=1.1)
    assert place(one)[2] > 5


def test_the_operations_of_the_twin_take_it():
    from _twin_helpers import sequence
    from spectramr_io.lesion_insert import insert_lesion
    from spectramr_io.patient_course import course
    from spectramr_io.scanner_twin import ScannerCondition, scan
    from spectramr_io.tissue_dephasing import with_r2_prime
    from spectramr_io.tissue_fibres import fibre_pools
    from spectramr_io.tissue_micro import uptake
    from spectramr_io.tissue_ops import blur, stack, tissue_mask
    from spectramr_io.vessel_volume import add_cerebral_paths

    layers = drawn()
    labels, names = codes(layers)
    got = patient_from_labels(labels, names, spacing_mm=SPACING, field_t=3.0)
    volume, restore = stack(got, "test")
    assert blur(tissue_mask(volume, "csf"), (1, 1, 1)).shape == volume.pd.shape
    assert len(restore(volume, lambda r: r)) == 28
    ksp = scan(
        sequence(ny=32, nx=32),
        got[14],
        ScannerCondition(3.0, n_coils=1, coil_seed=None),
        noise_seed=None,
    ).kspace
    assert bool(torch.isfinite(ksp.abs()).all()) and float(ksp.abs().max()) > 0
    assert fibre_pools(got[14]).record["pools"]
    white = tissue_mask(volume, "white_matter")
    z, y, x = white.nonzero()[len(white.nonzero()) // 2].tolist()
    mask = torch.zeros_like(white)
    mask[z - 1 : z + 2, y - 2 : y + 3, x - 2 : x + 3] = True
    ill = insert_lesion(got, mask, kind="ms_lesion")
    assert sum(float(m.lesion.sum()) for m in ill) > 0
    assert not torch.equal(uptake(ill, 5.0)[z].t1_ms, ill[z].t1_ms)
    states = course(got, [0, 200], kind="tumour", seed=3)
    assert len(states) == 2
    assert add_cerebral_paths(got)[14].record["vessel_paths"]
    assert with_r2_prime(got)[14].r2_prime is not None


def test_a_ball_of_air_in_water_makes_the_dipole_field():
    n, radius, mm = 64, 9.0, 3.0
    axis = (torch.arange(n) - n // 2) * mm
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    r = (x**2 + y**2 + z**2).sqrt()
    labels = torch.where(r > radius, 1, 2)
    labels[(x**2 + y**2 + z**2).sqrt() > 88] = 0
    names = {0: "background", 1: "csf", 2: "gas"}
    head = patient_from_labels(labels, names, spacing_mm=(mm, mm, mm), field_t=3.0)
    got = maps_b0(head, shim=0)
    volume = float((r <= radius).sum()) * mm**3
    cosine = z / r.clamp_min(1.0)
    size = -9.4 * -127.732 * volume / (4 * torch.pi * r.clamp_min(1.0) ** 3)
    near = (r > 1.6 * radius) & (r < 3 * radius)
    want = size * (3 * cosine**2 - 1)
    # Water in a ball of its own has no field inside, so the hole in it is all there is.
    unlike = (got - want)[near] - (got - want)[near].mean()
    assert float(unlike.abs().max()) < 0.12 * float(want[near].abs().max())


def test_the_field_of_its_air_is_that_of_the_patient_it_was_taken_from():
    spec = pt.PatientSpec("brain", "healthy", 5, tissue_cv=0.0, details=("sinuses",))
    layers = drawn(("sinuses",), slices=48)
    want = volume_b0(
        spec, matrix=64, fov_mm=224, slices=48, slice_mm=4.0, field_t=3.0, oversample=1, cell_mm=3.5
    )
    got = maps_b0(layers)
    assert got.shape == want.shape
    # Both are cut at the ends of the stack, each in its own way.
    solid = torch.stack([m.pd > 0.3 for m in layers])
    solid[:9] = solid[34:] = False
    assert float(torch.corrcoef(torch.stack([got[solid], want[solid]]))[0, 1]) > 0.8
    assert carry_b0(layers, got)[24].b0_hz.shape == (64, 64)


def test_values_of_the_caller_replace_the_table():
    layers = drawn(slices=8)
    labels, names = codes(layers)
    values = {"white_matter": {"t1": 700.0}}
    got = patient_from_labels(labels, names, spacing_mm=SPACING, field_t=3.0, values=values)
    own = got[4].labels == got[4].label_names.index("white_matter")
    assert bool((got[4].t1_ms[own] == 700.0).all())


def test_refusals_name_the_way_out():
    layers = drawn(slices=8)
    labels, names = codes(layers)
    how: dict[str, Any] = {"spacing_mm": SPACING, "field_t": 3.0}
    with pytest.raises(ValueError, match="no entry for the labels"):
        patient_from_labels(labels, dict(list(names.items())[1:]), **how)
    with pytest.raises(ValueError, match="no label \\['brainy'\\] in the twin"):
        patient_from_labels(labels, {**names, 5: "brainy"}, **how)
    with pytest.raises(ValueError, match="'SPL'"):
        patient_from_labels(labels, names, axes="SSL", **how)
    with pytest.raises(ValueError, match="integer tensor"):
        patient_from_labels(labels.float(), names, **how)
    with pytest.raises(ValueError, match="values for \\['muscle'\\]"):
        patient_from_labels(labels, names, values={"muscle": {"t1": 1.0}}, **how)
    with pytest.raises(ValueError, match="background alone"):
        patient_from_labels(torch.zeros(3, 4, 4, dtype=torch.int64), {0: "background"}, **how)
    with pytest.raises(ValueError, match="two or more slices"):
        maps_b0(layers[:1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_gives_the_patient_and_the_field_of_the_cpu():
    layers = drawn(slices=16)
    labels, names = codes(layers)
    host = patient_from_labels(labels, names, spacing_mm=SPACING, field_t=3.0)
    got = patient_from_labels(labels.cuda(), names, spacing_mm=SPACING, field_t=3.0)
    for a, b in zip(got, host, strict=True):
        assert (
            a.pd.is_cuda
            and torch.equal(a.labels.cpu(), b.labels)
            and torch.equal(a.t1_ms.cpu(), b.t1_ms)
        )
    field = maps_b0(got)
    assert field.is_cuda
    torch.testing.assert_close(field.cpu(), maps_b0(host), rtol=0, atol=0.5)
