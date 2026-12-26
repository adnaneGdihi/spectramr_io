"""The lesion carried to a breathing or heartbeat phase, against the analytic lesion the patient twin
draws there."""

from __future__ import annotations

import pytest
import torch
from spectramr_io import patient_twin as pt
from spectramr_io.lesion_carry import cell_positions, rest_points, sample_density
from spectramr_io.patient_volume import render_volume

# 2 mm cells, 41 slices 2 mm apart: the lesion's body and the liver's excursion of 15 mm.
SLICE, COUNT = 2.0, 41


def slices(spec, phase=(0.0, 0.0), count=COUNT, fov=380.0):
    return render_volume(
        spec, matrix=int(fov / 2), fov_mm=fov, slices=count, slice_mm=SLICE, field_t=1.5,
        oversample=1, phase=phase,
    )  # fmt: skip


def carried(rest, moved, density, origin, fov):
    cells = moved.pd.shape[-1]
    x = cell_positions(cells, fov, moved.oversample, density)
    z = torch.tensor(moved.record["volume"]["z_mm"])
    at = rest_points(rest.record, moved.record, x[None], x[:, None], z)
    return sample_density(density, origin, (SLICE, fov / cells, fov / cells), *at)


def dice(a, b):
    return float(2 * (a & b).sum() / (a.sum() + b.sum()).clamp_min(1))


@pytest.mark.parametrize(
    "anatomy, pathology, phase, fov, least",
    [
        ("abdomen", "liver_lesion", (1.0, 0.0), 400.0, 0.9),
        ("abdomen", "liver_lesion", (0.6, 0.0), 400.0, 0.9),
        ("heart", "infarct", (0.0, 1.0), 380.0, 0.75),
        ("heart", "infarct", (1.0, 0.5), 380.0, 0.65),
        ("prostate", "cancer", (1.0, 0.0), 400.0, 0.999),
    ],
)
def test_the_carried_lesion_is_the_one_the_twin_draws_at_that_phase(
    anatomy, pathology, phase, fov, least
):
    spec = pt.PatientSpec(anatomy, pathology, 5, severity=0.8)
    rest = slices(spec, fov=fov)
    density = torch.stack([m.lesion for m in rest])
    pixel = fov / int(fov / 2)
    edge = -(int(fov / 2) // 2) * pixel
    origin = (rest[0].record["volume"]["z_mm"], edge, edge)
    middle = slice(COUNT // 2 - 2, COUNT // 2 + 3)
    moved = slices(spec, phase, fov=fov)
    found = torch.stack(
        [carried(rest[COUNT // 2], m, density, origin, fov) > 0.5 for m in moved[middle]]
    )
    analytic = torch.stack([m.lesion > 0.5 for m in moved[middle]])
    still = torch.stack([m.lesion > 0.5 for m in rest[middle]])
    assert dice(found, analytic) >= least, (dice(found, analytic), dice(still, analytic))
    if anatomy != "prostate":
        assert dice(found, analytic) > dice(still, analytic)


def test_at_rest_every_point_stays_where_it_is():
    for anatomy in ("abdomen", "heart", "prostate", "brain"):
        spec = pt.PatientSpec(anatomy, "healthy", 1)
        record = slices(spec, count=1, fov=300.0 if anatomy != "brain" else 224.0)[0].record
        x, y, z = torch.linspace(-60, 60, 7), torch.linspace(-50, 50, 7), torch.zeros(7)
        for a, b in zip(rest_points(record, record, x, y, z), (x, y, z), strict=True):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=0)


def test_sampling_reads_cell_centres_and_is_zero_outside():
    density = torch.arange(24.0).reshape(2, 3, 4)
    z, y, x = torch.tensor([1.0, 0.5, 9.0]), torch.tensor([12.0, 10.0, 10.0]), torch.full((3,), 8.0)
    out = sample_density(density, (0.0, 10.0, 5.0), (1.0, 2.0, 1.0), x, y, z)
    assert out.tolist() == pytest.approx([19.0, 9.0, 0.0])
    with pytest.raises(ValueError, match="2 or more"):
        sample_density(density[:1], (0, 0, 0), (1, 1, 1), x, y, z)


def test_an_anatomy_without_a_displacement_is_refused():
    with pytest.raises(ValueError, match="no displacement of anatomy 'knee'"):
        rest_points({"anatomy": "knee"}, {}, 0, 0, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_the_cpu():
    spec = pt.PatientSpec("heart", "healthy", 2)
    rest, moved = (slices(spec, p, count=1)[0].record for p in ((0.0, 0.0), (0.7, 0.4)))
    density = torch.rand(9, 30, 30, generator=torch.Generator().manual_seed(0))
    out = []
    for device in ("cpu", "cuda"):
        x = torch.linspace(-20, 40, 50, device=device)
        at = rest_points(rest, moved, x[None], x[:, None], torch.tensor(1.0, device=device))
        out.append(sample_density(density.to(device), (-8, -30, -10), (2, 2, 2), *at).cpu())
    torch.testing.assert_close(*out, atol=1e-4, rtol=0)
