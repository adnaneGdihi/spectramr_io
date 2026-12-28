"""Both ventricles pump the same volume: counted on rendered cells, and for the blood of every drawn patient."""

import numpy as np
import pytest
import torch
from spectramr_io.chamber_flow import chambers
from spectramr_io.heart_function import HeartFunction, ventricle_truth
from spectramr_io.heart_rhythm import Heartbeat, heart_state
from spectramr_io.lesion_carry import cell_positions
from spectramr_io.patient_twin import PatientSpec, render_phases
from spectramr_io.patient_volume import render_volume
from spectramr_io.rhythm_draws import draw_beats
from test_scanner_closed import devices

HEARTS = {
    "healthy": ("healthy", {}, {"ejection_fraction": (0.55, 0.7), "cavity": 1.1}),
    "wide and strong": ("healthy", {}, {"ejection_fraction": 0.75, "cavity": 1.2}),
    "wide and weak": ("healthy", {}, {"ejection_fraction": 0.25, "cavity": 1.3}),
    "as drawn": ("healthy", {}, {}),
    "infarct": ("infarct", {"stage": "acute", "severity": 0.8}, {"wall_motion": "dyskinetic"}),
    "scar": ("infarct", {"stage": "chronic", "severity": 0.6}, {"ejection_fraction": (0.25, 0.5)}),
}


def spec(name, seed):
    pathology, given, function = HEARTS[name]
    return PatientSpec("heart", pathology, seed, heart=HeartFunction(**function), **given)


def flows(name, seed):
    """The ventricles of the patient as volumes of blood, and their record at end-diastole and end-systole."""
    ends = render_phases(
        spec(name, seed), [(0, 0), (0, 1)], matrix=100, oversample=1, fov_mm=360.0, field_t=1.5
    )
    return chambers(*ends, 1.5), [m.record["heart"] for m in ends]


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("name", HEARTS)
def test_the_cells_of_a_stack_pump_the_same_volume_on_both_sides(name, device):
    kw = {"matrix": 128, "fov_mm": 360.0, "slices": 61, "slice_mm": 2.0, "field_t": 1.5}
    left, right = [], []
    for beat in (0.0, 0.5, 1.0):
        n = [0, 0]
        for maps in render_volume(spec(name, 5), phase=(0.0, beat), device=device, **kw):
            of, cavity = maps.record["heart"]["right"], ventricle_truth(maps)["cavity"]
            blood = maps.labels == maps.label_names.index("blood")
            y, x = (cell_positions(256, 360.0, 2, maps.pd) - c for c in of["centre_mm"][1::-1])
            a, b, _ = of["now_mm"]
            near = (x / a) ** 2 + (y[:, None] / b) ** 2 <= 1
            n = [n[0] + int(cavity.sum()), n[1] + int((blood & near & ~cavity).sum())]
        left, right = (
            [*was, v * (360.0 / 256) ** 2 * 2e-3] for was, v in zip((left, right), n, strict=True)
        )
        assert right[-1] == pytest.approx(of["volume_ml"], rel=0.01)
    for beat in (1, 2):
        assert right[0] - right[beat] == pytest.approx(left[0] - left[beat], abs=1.5)


@pytest.mark.parametrize("name", HEARTS)
def test_both_sides_of_every_drawn_patient_eject_the_same(name):
    beats = np.array([0.0, 0.3, 0.7, 1.0, 1.25, 1.5])
    found = []
    for seed in range(40):
        both, (rest, end) = flows(name, seed)
        ejected = {k: c.total(0.0) - c.total(beats) for k, c in both.items()}
        assert ejected["right"] == pytest.approx(ejected["left"], rel=0.01, abs=0.2), seed
        right = rest["right"]
        stroke = rest["end_diastolic_ml"] - rest["end_systolic_ml"]
        assert right["end_diastolic_ml"] - right["end_systolic_ml"] == pytest.approx(stroke)
        # The blood is that of the ventricle that is drawn.
        for heart, beat in ((rest, 0.0), (end, 1.0)):
            assert both["right"].total(beat) == pytest.approx(heart["right"]["volume_ml"], rel=0.01)
        found.append([right["ejection_fraction"], right["end_diastolic_ml"]])
    fraction, volume = np.asarray(found).T
    assert fraction.max() <= 0.74 + 1e-9
    if name == "as drawn":  # Kawel-Boehm 2020, table 10: 0.57 +- 0.08 in men, 0.60 +- 0.07 in women
        assert fraction.mean() == pytest.approx(0.585, abs=0.02) and fraction.min() > 0.48
        assert volume.min() > 68 and volume.max() < 244


@pytest.mark.parametrize("rhythm", ["variable", "ectopic", "atrial_fibrillation"])
def test_irregular_beats_pump_the_same_on_both_sides(rhythm):
    both = flows("as drawn", 3)[0]
    beat = draw_beats(Heartbeat(850.0), rhythm, 2, 30.0)
    level = heart_state(np.arange(6000) * 5e-3, beat, 5e-3).contraction
    out = {k: -np.minimum(np.diff(c.total(level)), 0).sum() for k, c in both.items()}
    assert out["left"] > 1000
    assert out["right"] == pytest.approx(out["left"], rel=0.005)


def test_without_a_function_the_right_ventricle_is_drawn_as_before():
    maps = render_phases(PatientSpec("heart", "healthy", 5), [(0, 1)], matrix=64, fov_mm=360.0, field_t=1.5)[0]  # fmt: skip
    assert "heart" not in maps.record
    given = render_phases(spec("as drawn", 5), [(0, 1)], matrix=64, fov_mm=360.0, field_t=1.5)[0]
    assert not torch.equal(maps.labels, given.labels)
