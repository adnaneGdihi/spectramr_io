"""The thorax: what is drawn and how it narrows, the breath and the beat, its diseases, and what the rest of the library makes of it."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _patient import healthy, render, spin_echo
from _twin_helpers import combined, sequence
from scipy import ndimage
from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io.lung_breath import LungBreath
from spectramr_io.patient_susceptibility import patient_b0
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition, scan

SHOWN = {"fat", "muscle", "bone", "marrow", "csf", "cartilage", "blood", "myocardium", "lung", "gas", "vertebral_marrow", "spinal_cord"}  # fmt: skip
MAPS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")
#: Each disease and the tissues whose place it may take.
LESIONS = {
    "lung_nodule": {"lung", "blood"}, "pleural_effusion": {"lung", "blood"}, "pneumonia": {"lung"}, "emphysema": {"lung"},
    "lung_fibrosis": {"lung"}, "pulmonary_embolism": {"blood"}, "pericardial_effusion": {"fat", "lung"},
}  # fmt: skip


def of(pathology="healthy", seed=1, **kw):
    return pt.PatientSpec("thorax", pathology, seed, **kw)


def volume(spec, slices=51, step=6.0, **kw):
    layers = render_volume(
        spec, matrix=140, fov_mm=420.0, slices=slices, slice_mm=step, field_t=3.0, oversample=1, **kw
    )
    return layers, torch.stack([m.labels for m in layers]).numpy(), layers[0].label_names


def test_the_middle_slice_shows_the_chest():
    for seed in range(6):
        m = render(of(seed=seed))
        found = {m.label_names[i] for i in m.labels.unique().tolist()}
        assert found >= SHOWN - {"gas"}, seed
        assert not m.lesion.any()


def test_the_chest_is_right_as_a_volume():
    _, a, names = volume(of())
    code = {n: names.index(n) for n in names}
    lung = a == code["lung"]
    # Two lungs, each going to an apex, with a domed floor.
    pieces, n = ndimage.label(lung)
    sizes = np.sort(ndimage.sum(lung, pieces, range(1, n + 1)))[::-1]
    assert len(sizes) >= 2 and sizes[1] > 0.6 * sizes[0]
    area = lung.sum((1, 2))
    assert area[47] < 0.35 * area[25] and area[5] < 0.7 * area[25]
    body = (a > 0).sum((1, 2))
    assert body[48] < 0.8 * body[20]
    # Ribs are oblique rings: no column of the grid is bone from end to end but in the spine.
    bone = np.isin(a, [code["bone"], code["marrow"]])
    beside = np.abs(np.arange(140) - 70) > 20
    assert bone[:, :, beside].mean(0).max() < 0.75
    ring = bone[:, 70, :]  # a coronal cut meets each rib as a piece of its own
    assert ndimage.label(ring[:, :60])[1] >= 7


def test_a_breath_lowers_the_diaphragm_and_a_beat_empties_the_ventricles():
    layers, rest, names = volume(of(), slices=26, step=6.0)
    _, breath, _ = volume(of(), slices=26, step=6.0, phase=(1.0, 0.0))
    liver, lung = names.index("liver"), names.index("lung")
    assert (breath == lung).sum() > 1.03 * (rest == lung).sum()
    top = [np.nonzero((a == liver).any((1, 2)))[0].max() for a in (rest, breath)]
    assert top[1] < top[0]
    late = render(of(), phase=(0.0, 1.0))
    a, b = (m.record["lv_radii_mm"] for m in (layers[0], late))
    assert b[0] < 0.75 * a[0] and b[1] - b[0] > 1.3 * (a[1] - a[0])


def test_the_lungs_hold_more_air_as_they_fill():
    m = [render(of(lungs=LungBreath()), phase=(p, 0.0)) for p in (0.0, 1.0)]
    pd = [float(k.pd[k.labels == k.label_names.index("lung")].median()) for k in m]
    assert pd[1] / pd[0] == pytest.approx(2800 / 3300, rel=1e-3)


@pytest.mark.parametrize("pathology", LESIONS)
def test_a_lesion_lies_in_its_host_and_grows(pathology):
    hosts, sizes = LESIONS[pathology], []
    for severity in (0.2, 0.6, 1.0):
        layers, _, names = volume(of(pathology, 2, severity=severity), slices=26, step=10.0)
        plain = volume(of("healthy", 2), slices=26, step=10.0)[1]
        inside = torch.stack([m.lesion for m in layers]).numpy() > 0
        assert {names[i] for i in np.unique(plain[inside])} <= hosts
        masks = torch.stack([pt.disease_masks(m)[pathology] for m in layers]).numpy()
        assert np.array_equal(inside, masks)
        sizes.append(int(inside.sum()))
    assert 0 < sizes[0] < sizes[1] < sizes[2]


def test_a_lesion_changes_nothing_beside_it():
    for pathology in LESIONS:
        spec = of(pathology, 4)
        m, plain = render(spec), healthy(spec)
        outside = m.lesion.numpy() == 0
        for name in MAPS:
            assert np.array_equal(getattr(m, name).numpy()[outside], getattr(plain, name).numpy()[outside]), name


def test_an_effusion_stands_level_behind_the_lung():
    layers, _, _ = volume(of("pleural_effusion", 1, severity=0.6), slices=26, step=10.0)
    m = layers[0]
    y = (np.arange(140) + 0.5) * 3.0 - 210.0 - 1.5
    rows = (torch.stack([m.lesion for m in layers]).numpy() > 0).any((0, 2))
    assert y[rows].min() == pytest.approx(m.record["level_y_mm"], abs=4.0)


def test_a_scan_shows_fluid_bright_and_lung_dark():
    m = render(of("pleural_effusion", 1, severity=1.0), matrix=96)
    seq = sequence(ny=96, nx=96, te_ms=80.0, tr_ms=4000.0, fov_mm=m.fov_mm, slice_mm=m.slice_mm, dwell_us=6.0)
    seen = combined(scan(seq, m, ScannerCondition(3.0, 4, coil_seed=0), noise_seed=None))
    small = lambda mask: mask.reshape(96, 2, 96, 2).all((1, 3))  # noqa: E731
    fluid = small(m.lesion.numpy() > 0)
    lung = small(m.labels.numpy() == m.label_names.index("lung"))
    assert fluid.sum() > 20 and seen[fluid].mean() > 4 * seen[lung].mean()
    assert spin_echo(m, 0)[m.lesion.numpy() > 0].mean() > 0.2


def test_the_field_is_worst_beside_the_lung():
    field = np.asarray(patient_b0(of(), matrix=128, fov_mm=420.0, field_t=3.0))
    body = render(of()).labels.numpy() > 0
    assert field.shape == body.shape and np.isfinite(field).all()
    assert 50 < np.percentile(np.abs(field[body]), 99) < 1000


def test_a_disease_of_the_chest_is_of_the_thorax():
    with pytest.raises(ValueError, match="lung_nodule"):
        render(pt.PatientSpec("abdomen", "lung_nodule", 1))
    with pytest.raises(ValueError, match="lungs is a heart option"):
        render(pt.PatientSpec("abdomen", "healthy", 1, lungs=LungBreath()))


@pytest.mark.skipif(not (gpu.available() and torch.cuda.is_available()), reason="needs CUDA")
def test_cuda_draws_the_same_chest():
    for pathology in ("healthy", *LESIONS):
        a, b = (render(of(pathology, 3), device=d) for d in ("cpu", "cuda"))
        for name in MAPS:
            same = (getattr(a, name) == getattr(b, name).cpu()).double().mean()
            assert float(same) > 0.9999, (pathology, name)
