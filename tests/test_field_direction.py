"""The field of the gas in a patient under an upright or an open magnet, and the heart that lies between the lungs."""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_susceptibility as ps
from spectramr_io.patient_twin import PatientSpec
from spectramr_io.patient_volume import render_volume

GRID: dict[str, Any] = {"matrix": 32, "fov_mm": 400.0, "field_t": 0.5}
SPEC = PatientSpec("prostate", "healthy", 2)


def test_the_bore_is_the_default_and_an_axis_is_its_direction():
    plain = ps.patient_b0(SPEC, **GRID)
    assert torch.equal(plain, ps.patient_b0(SPEC, **GRID, b0="z"))
    upright = ps.patient_b0(SPEC, **GRID, b0="y")
    assert torch.equal(upright, ps.patient_b0(SPEC, **GRID, b0=(0.0, 2.0, 0.0)))
    assert float((upright - plain).abs().max()) > 0.2 * float(plain.abs().max())
    assert ps.field_direction("knee") == (0.0, 1.0, 0.0)


def test_every_function_takes_the_direction():
    across = ps.patient_b0(SPEC, **GRID, b0="x", offset_mm=20.0)
    field, through = ps.patient_b0_spread(SPEC, slice_mm=5.0, **GRID, b0="x", offset_mm=20.0)
    assert torch.equal(field, across) and float(through.max()) > 0
    slab = [ps.volume_b0(SPEC, slices=3, slice_mm=5.0, **GRID, b0=b, shim=0) for b in ("x", "z")]
    assert not torch.allclose(*slab, atol=0.5)


@pytest.mark.parametrize("anatomy", ["heart", "breast"])
def test_the_heart_between_the_lungs_is_tissue(anatomy):
    """The heart between the lungs is water to the field, not lung: 300 to 900 ml of it."""
    stack = render_volume(PatientSpec(anatomy, "healthy", 1), matrix=80, fov_mm=400.0, slices=60, slice_mm=5.0,
                          field_t=1.5, oversample=1)  # fmt: skip
    names, labels = stack[0].label_names, torch.stack([m.labels for m in stack])
    heart = (labels == names.index("myocardium")) | (labels == names.index("blood"))
    assert 300 < float(heart.sum()) * 0.125 < 900
    assert (ps.susceptibility_of(stack)[heart] == ps.WATER_PPM).all()


def test_refusals():
    for b0, match in (
        ("w", "'x', 'y', 'z'"),
        ((0.0, 0.0, 0.0), "direction"),
        ((1.0, 0.0), "direction"),
    ):
        with pytest.raises(ValueError, match=match):
            ps.patient_b0(SPEC, **GRID, b0=b0)
