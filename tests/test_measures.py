"""Organ, ventricle, wall and vessel measures against analytic shapes and SimpleITK."""

import math

import numpy as np
import pytest
import torch
from spectramr_io.measures import (
    organ_measures,
    ventricle_function,
    vessel_flow_measures,
    wall_thickness,
)

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def rotation(deg=(20.0, -35.0, 50.0)):
    out = np.eye(3)
    for axis, angle in enumerate(np.radians(deg)):
        i, j = [a for a in range(3) if a != axis]
        r = np.eye(3)
        r[i, i] = r[j, j] = math.cos(angle)
        r[i, j], r[j, i] = -math.sin(angle), math.sin(angle)
        out = r @ out
    return out


def grid(shape, spacing, turn, device="cpu"):
    """An affine centred on the grid and the RAS position of every voxel."""
    affine = np.eye(4)
    affine[:3, :3] = turn @ np.diag(spacing)
    affine[:3, 3] = -affine[:3, :3] @ ((np.array(shape) - 1) / 2) + [10.0, -4.0, 7.0]
    index = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    return affine, index @ affine[:3, :3].T + affine[:3, 3] - [10.0, -4.0, 7.0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("spacing", "turn"),
    [((1.0, 1.0, 1.0), np.eye(3)), ((0.8, 1.0, 2.5), rotation())],
    ids=["isotropic", "oblique"],
)
def test_ellipsoid(spacing, turn, device):
    half = np.array([30.0, 20.0, 14.0])
    body = rotation((10.0, 25.0, -15.0))
    size = [int(80 / s) for s in spacing]
    affine, at = grid(size, spacing, turn)
    inside = (((at @ body) / half) ** 2).sum(-1) <= 1
    labels = torch.as_tensor(inside * 3, dtype=torch.int16, device=device)
    got = organ_measures(labels, affine)[3]
    volume = 4 / 3 * math.pi * half.prod() / 1000
    assert got.volume_ml == pytest.approx(volume, rel=0.01)
    a, b, c = half
    p = 1.6075  # Knud Thomsen's approximation, within 1.1 %
    area = 4 * math.pi * (((a * b) ** p + (a * c) ** p + (b * c) ** p) / 3) ** (1 / p)
    assert got.surface_mm2 == pytest.approx(area, rel=0.03)
    np.testing.assert_allclose(got.centroid_mm, [10, -4, 7], atol=0.3)
    # The widths are those of the voxels, up to a voxel diagonal wider than the shape.
    np.testing.assert_allclose(got.principal_mm, 2 * half, atol=math.hypot(*spacing))
    world = 2 * np.sqrt((body**2) @ (half**2))
    np.testing.assert_allclose(got.extents_mm, world, atol=math.hypot(*spacing))


def test_organ_labels_and_refusals():
    labels = torch.zeros((8, 8, 8), dtype=torch.uint8)
    labels[1:3, 1:4, 1:5], labels[5:, 5:, 5:] = 1, 2
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    got = organ_measures(labels, affine)
    assert sorted(got) == [1, 2] and got[1].voxels == 24
    assert got[1].volume_ml == pytest.approx(24 * 24 / 1000)
    assert got[1].extents_mm == pytest.approx((4, 9, 16))
    with pytest.raises(ValueError, match="label 7"):
        organ_measures(labels, affine, ids=[7])
    with pytest.raises(ValueError, match="integer"):
        organ_measures(labels.float(), affine)
    with pytest.raises(ValueError, match="affine"):
        organ_measures(labels, np.zeros((4, 4)))


def test_volume_and_surface_against_simpleitk():
    sitk = pytest.importorskip("SimpleITK")
    affine, at = grid((48, 48, 48), (1.0, 1.0, 1.0), np.eye(3))
    inside = (at**2).sum(-1) <= 18**2
    got = organ_measures(torch.as_tensor(inside.astype(np.int16)), affine)[1]
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(sitk.GetImageFromArray(inside.astype(np.uint8).T))
    assert got.volume_ml * 1000 == pytest.approx(stats.GetPhysicalSize(1))
    assert got.surface_mm2 == pytest.approx(stats.GetPerimeter(1), rel=0.02)


def heart(radius, outer, turn, spacing=(1.0, 1.0, 8.0), slices=9, device="cpu"):
    """A short-axis stack: a cylinder cavity (1) in a wall (2) of outer radius ``outer(angle)``, a
    right ventricle (3) beside it. ``angle`` is 180 degrees towards the right ventricle and turns
    by the right-hand rule about the slice axis, which runs from base to apex."""
    affine, at = grid((96, 96, slices), spacing, turn)
    local = at @ turn  # mm along the in-plane axes
    x, y = local[..., 0], local[..., 1]
    r = np.hypot(x, y)
    angle = (np.degrees(np.arctan2(y, x)) + 0.0) % 360  # RV towards -x: 180 degrees
    labels = np.zeros(r.shape, np.int16)
    labels[r <= radius] = 1
    labels[(r > radius) & (r <= outer(angle))] = 2
    labels[((x + 36) ** 2 + y**2 <= 8**2) & (labels == 0)] = 3
    return torch.as_tensor(labels, device=device), affine


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("turn", [np.eye(3), rotation()], ids=["axial", "oblique"])
def test_wall_segments(turn, device):
    def outer(angle):
        return 28.0 + 6.0 * ((angle >= 60) & (angle < 120))  # the anterior sector

    labels, affine = heart(18.0, outer, turn, device=device)
    got = wall_thickness(labels, affine, blood=1, myocardium=2, right_blood=3, base="first")
    for segment, thickness in got.items():
        want = 16.0 if segment in (1, 7) else 10.0
        if segment == 13:  # apical anterior spans 90 degrees, 60 of them thick
            assert 13.0 < thickness < 15.0, got
        elif segment in (14, 16):
            assert 9.5 < thickness < 11.5, got
        else:
            assert thickness == pytest.approx(want, abs=0.5), (segment, got)
    flipped = wall_thickness(labels, affine, blood=1, myocardium=2, right_blood=3, base="last")
    # Seen the other way round the anterior sector is the inferior one.
    assert flipped[4] == pytest.approx(16.0, abs=0.5) and flipped[1] == pytest.approx(10.0, abs=0.5)
    with pytest.raises(ValueError, match="base"):
        wall_thickness(labels, affine, blood=1, myocardium=2, right_blood=3, base="up")


@pytest.mark.parametrize("device", DEVICES)
def test_ventricle_function(device):
    radii = [25.0, 21.0, 17.0, 21.0]
    frames = [
        heart(r, lambda a, r=r: math.sqrt(r**2 + 600), rotation(), device=device) for r in radii
    ]
    labels = torch.stack([f[0] for f in frames], -1)
    got = ventricle_function(labels, frames[0][1], blood=1, myocardium=2, heart_rate_bpm=70)
    height = 9 * 8.0
    edv, esv = (math.pi * r**2 * height / 1000 for r in (25.0, 17.0))
    assert (got.ed_frame, got.es_frame) == (0, 2)
    assert got.edv_ml == pytest.approx(edv, rel=0.01) and got.esv_ml == pytest.approx(esv, rel=0.01)
    assert got.stroke_ml == pytest.approx(edv - esv, rel=0.02)
    assert got.ejection_fraction == pytest.approx(1 - 17**2 / 25**2, abs=0.01)
    assert got.output_l_min == pytest.approx((edv - esv) * 70 / 1000, rel=0.02)
    mass = math.pi * 600 * height / 1000 * 1.05
    assert got.mass_ed_g == pytest.approx(mass, rel=0.02)
    assert got.mass_es_g == pytest.approx(mass, rel=0.02)
    with pytest.raises(ValueError, match="absent"):
        ventricle_function(labels, frames[0][1], blood=9)


@pytest.mark.parametrize("device", DEVICES)
def test_poiseuille_flow(device):
    n, pixel, radius, period = 128, 0.25, 10.0, 900.0
    y, x = (np.indices((n, n)) - (n - 1) / 2) * pixel
    r = np.hypot(x, y)
    mask = torch.as_tensor(r <= radius, device=device)
    phase = np.arange(20) / 20
    peak = 20.0 + 60.0 * np.cos(2 * np.pi * phase)  # cm/s, backward for part of the beat
    v = peak[:, None, None] * np.where(r <= radius, 1 - (r / radius) ** 2, 9.0)
    got = vessel_flow_measures(
        torch.as_tensor(v, device=device), mask, pixel_area_mm2=pixel**2, period_ms=period
    )
    area = math.pi * radius**2
    flow = peak / 2 * area / 100
    np.testing.assert_allclose(got.flow_ml_s, flow, rtol=2e-3)
    np.testing.assert_allclose(got.mean_cm_s, peak / 2, rtol=2e-3)
    np.testing.assert_allclose(got.peak_cm_s, np.abs(peak), rtol=2e-3)
    np.testing.assert_allclose(got.area_mm2, area, rtol=2e-3)
    assert got.net_ml == pytest.approx(flow.mean() * 0.9, rel=2e-3)
    assert got.backward_ml == pytest.approx(np.clip(-flow, 0, None).mean() * 0.9, rel=2e-3)
    assert got.output_l_min == pytest.approx(flow.mean() * 60 / 1000, rel=2e-3)
    assert got.regurgitant_fraction == pytest.approx(got.backward_ml / got.forward_ml)
    with pytest.raises(ValueError, match="empty"):
        vessel_flow_measures(torch.zeros(2, 4, 4), torch.zeros(4, 4, dtype=torch.bool),
                             pixel_area_mm2=1.0, period_ms=1.0)  # fmt: skip
