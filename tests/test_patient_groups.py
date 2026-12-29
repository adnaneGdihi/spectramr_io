"""Patients of every part of the body in one run: they agree on what they share, and drawing one leaves the others as they were."""

from __future__ import annotations

from collections import defaultdict

import pytest
import torch
from _validation import PEOPLE, check_disease, check_organs
from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume

#: One disease for each row, of the chest, the trunk and the head, the spine and the joints in turn.
SICK = (
    ("thorax", "pleural_effusion"),
    ("abdomen+true_shape", "cirrhosis"),
    ("brain+true_shape", "meningioma"),
    ("female_pelvis", "fibroid"),
    ("lumbar_spine+true_shape", "vertebral_fracture"),
    ("thorax", "lung_nodule"),
    ("neck+true_shape", "thyroid_nodule"),
    ("prostate+true_shape", "benign_hyperplasia"),
    ("hip", "avascular_necrosis"),
)
#: Labels that several diseases share on purpose.
SHARED = {"oedema", "renal_cyst", "marrow_oedema", "effusion"}
COLUMNS = ("t1_ms", "t2_ms", "pd", "adc")


def coarse(person, **kw):
    spec = pt.PatientSpec(person.anatomy, "healthy", 1, details=person.details, **kw)
    step = min(person.reach_mm, 150) / 7
    return render_volume(
        spec, matrix=96, fov_mm=person.fov_mm, slices=15, slice_mm=step, field_t=3.0, oversample=1
    )


def test_a_tissue_of_one_patient_has_the_same_values_in_every_anatomy():
    held = defaultdict(set)
    for person in PEOPLE:
        for m in coarse(person):
            for i in m.labels.unique().tolist():
                own = m.labels == i
                # The knee has no diffusion of its own.
                names = COLUMNS[:3] if person.anatomy == "knee" else COLUMNS
                for name in names:
                    held[m.label_names[i], name].update(getattr(m, name)[own].unique().tolist())
    # Grey and white matter share a label there.
    several = {name for (name, _), values in held.items() if len(values) > 1}
    assert several == {"spinal_cord", "cerebellum_brainstem"}
    assert max(map(len, held.values())) == 2
    assert len({name for name, _ in held}) > 45


def test_a_label_belongs_to_one_disease():
    of = defaultdict(list)
    for disease, labels in pt.LESION_LABELS.items():
        for label in labels:
            of[label].append(disease)
    shared = {name for name, diseases in of.items() if len(diseases) > 1}
    assert {name for name in shared if not name.startswith("haemorrhage_")} == SHARED
    names = coarse(PEOPLE[0])[0].label_names
    assert len(names) == len(set(names)) < 255


@pytest.mark.parametrize("order", [1, -1])
def test_patients_of_all_groups_hold_in_one_run(order):
    rows = {p.name: p for p in PEOPLE}
    first = coarse(rows["thorax"])
    for name, disease in SICK[::order]:
        check_organs(rows[name], seed=1)
        check_disease(rows[name], disease, None)
    for a, b in zip(first, coarse(rows["thorax"]), strict=True):
        assert torch.equal(a.labels, b.labels) and torch.equal(a.t1_ms, b.t1_ms)
