"""Local-correlation deformation, ``to_template``, label transfer and region statistics against
heads with a known warp."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _spatial_device import device
from _spatial_phantom import DEVICES, affine, dice, grid, head, structures, turn
from spectramr_io import spatial

TEMPLATE = grid((56, 68, 60), (3.0, 3.0, 3.0))
MOVE = affine(turn((0.1, 0.0, 0.1)), (3, 0, -2))


def _warp(at) -> torch.Tensor:
    """A smooth displacement of up to about 9 mm: the difference between two people."""
    index = np.stack(np.meshgrid(*[np.arange(n) for n in at.size], indexing="ij"), -1)
    x, y, z = np.moveaxis(at.points(index), -1, 0) / 40
    d = np.stack((np.sin(2 * x + y), np.cos(y - 2 * z), np.sin(2 * z + 0.5 * x))) * 6
    return torch.tensor(d * np.exp(-(x**2 + y**2 + z**2) / 6), dtype=torch.float32)


def _pair(dev, scan_grid):
    """A T1 template, its structures, and a T2 scan of a head that is warped and moved, with its
    true structures."""
    template = head(TEMPLATE)[0].to(dev)
    atlas = structures(TEMPLATE).to(dev)
    # The scan point y holds the template at x with y = MOVE(x + warp(x)).
    back = spatial.invert_displacement(_warp(TEMPLATE).to(dev), TEMPLATE, iterations=60)
    turned = torch.einsum(
        "ab,bxyz->axyz", torch.tensor(MOVE[:3, :3], dtype=torch.float32, device=dev), back
    )

    def seen(x, **kw):
        lift = spatial.resample_to(turned, TEMPLATE, scan_grid, spatial.invert(MOVE))
        return spatial.resample_to(
            x, TEMPLATE, scan_grid, spatial.invert(MOVE), displacement=lift, **kw
        )

    contrast = head(TEMPLATE, contrast="T2", noise=1)[0].to(dev)
    truth = seen(atlas.float(), interpolation="nearest").long()
    return template, atlas, seen(contrast), truth


def _overlap(a, b) -> float:
    return float(
        np.mean([float(dice(a == v, b == v)) for v in range(1, 25) if (b == v).sum() > 20])
    )


@pytest.mark.parametrize("where", DEVICES)
@pytest.mark.parametrize(
    "axes",
    [np.diag((-1.0, -1, 1)), np.eye(3), turn((0.2, 0.1, -0.15)) @ np.eye(3)[[0, 2, 1]]],
    ids=["flipped", "plain", "oblique"],
)
def test_to_template_across_contrasts_and_labels_back(where, axes) -> None:
    dev = device(where)
    scan_grid = grid((66, 72, 66), (2.8, 3.0, 2.8), axes)
    template, atlas, scan, truth = _pair(dev, scan_grid)
    brain_t = structures(TEMPLATE).to(dev) >= 0
    brain_t &= head(TEMPLATE)[1].to(dev)
    got = spatial.to_template(scan, scan_grid, template, TEMPLATE, iterations=(40, 60, 30))
    labels = got.labels_to_scan(atlas)
    affine_only = spatial.transfer_labels(atlas, TEMPLATE, scan_grid, got.inverse_matrix)
    assert _overlap(labels, truth) > _overlap(affine_only, truth) + 0.1
    assert _overlap(labels, truth) > 0.72
    assert got.correlation > got.correlation_affine + 0.02
    assert got.min_jacobian > 0
    assert got.dice is None
    # There and back again returns to the same point.
    there = got.to_template(got.to_scan(template))
    assert (there - template)[brain_t].abs().mean() < 0.04


@pytest.mark.parametrize("where", DEVICES)
def test_brain_to_brain_reports_overlap_and_repeats(where) -> None:
    dev = device(where)
    scan_grid = grid((66, 72, 66), (2.8, 3.0, 2.8))
    template, _, scan, _ = _pair(dev, scan_grid)
    mask = head(TEMPLATE)[1].to(dev)
    true = spatial.to_template(scan, scan_grid, template, TEMPLATE, iterations=(0, 0, 0))
    scan_mask = true.to_scan(mask.float(), interpolation="nearest") > 0.5
    masks = {"scan_mask": scan_mask, "template_mask": mask, "iterations": (20, 20, 10)}
    got = spatial.to_template(scan, scan_grid, template, TEMPLATE, **masks)
    assert got.dice > 0.9
    again = spatial.to_template(scan, scan_grid, template, TEMPLATE, **masks)
    assert torch.equal(got.displacement, again.displacement)
    assert torch.equal(got.inverse_displacement, again.inverse_displacement)
    with pytest.warns(UserWarning, match="template_mask holds"):
        spatial.to_template(
            scan, scan_grid, template, TEMPLATE, template_mask=template > 0.01,
            iterations=(0, 0, 0),
        )  # fmt: skip
    with pytest.raises(ValueError, match="template_mask"):
        spatial.to_template(scan, scan_grid, template, TEMPLATE, scan_mask=scan_mask)


@pytest.mark.parametrize("where", DEVICES)
def test_inverse_displacement_undoes_the_field_and_matches_itk(where) -> None:
    d = _warp(TEMPLATE).to(device(where))
    v = spatial.invert_displacement(d, TEMPLATE)
    there = spatial.resample_to(d, TEMPLATE, TEMPLATE, displacement=v)
    assert (v + there)[:, 5:-5, 5:-5, 5:-5].abs().max() < 0.05
    sitk = pytest.importorskip("SimpleITK")
    image = sitk.GetImageFromArray(
        d.cpu().numpy().astype(np.float64).transpose(3, 2, 1, 0), isVector=True
    )
    m = TEMPLATE.floats()
    image.SetOrigin(m[3:6])
    image.SetSpacing(m[6:9])
    image.SetDirection(m[9:])
    ref = sitk.GetArrayFromImage(sitk.InvertDisplacementField(image, 50, 1e-4, 1e-4, True))
    ref = torch.tensor(ref.transpose(3, 2, 1, 0).copy(), dtype=torch.float32)
    assert (v.cpu() - ref)[:, 8:-8, 8:-8, 8:-8].abs().max() < 0.3


@pytest.mark.parametrize("where", DEVICES)
def test_transfer_labels_methods_and_refusals(where) -> None:
    dev = device(where)
    atlas = structures(TEMPLATE).to(dev)
    for method in ("linear", "nearest"):
        same = spatial.transfer_labels(atlas, TEMPLATE, TEMPLATE, method=method)
        assert torch.equal(same, atlas)
    far = spatial.transfer_labels(atlas + 3, TEMPLATE, TEMPLATE, affine(np.eye(3), (900, 0, 0)))
    assert not far.any()
    with pytest.raises(ValueError, match="method"):
        spatial.transfer_labels(atlas, TEMPLATE, TEMPLATE, method="cubic")
    with pytest.raises(ValueError, match="whole numbers"):
        spatial.transfer_labels(atlas * 0.5, TEMPLATE, TEMPLATE)


@pytest.mark.parametrize("where", DEVICES)
def test_fusion_by_vote_and_by_local_weight(where) -> None:
    dev = device(where)
    truth = structures(TEMPLATE).to(dev)
    target = head(TEMPLATE)[0].to(dev)
    wrong = torch.roll(truth, 4, 0)
    assert torch.equal(spatial.fuse_labels([truth, wrong, truth]), truth)
    images = [target, torch.roll(target, 4, 0), torch.roll(target, 4, 0)]
    plain = spatial.fuse_labels([truth, wrong, wrong])
    weighted = spatial.fuse_labels([truth, wrong, wrong], images=images, target=target)
    assert torch.equal(plain, wrong)
    assert _overlap(weighted, truth) > _overlap(plain, truth) + 0.2
    with pytest.raises(ValueError, match="both"):
        spatial.fuse_labels([truth], images=images)


@pytest.mark.parametrize("where", DEVICES)
def test_region_statistics_against_numpy(where) -> None:
    dev = device(where)
    labels = structures(TEMPLATE)
    values = head(TEMPLATE)[0]
    got = spatial.region_statistics(labels.to(dev), TEMPLATE, values.to(dev))
    assert set(got) == set(np.unique(labels)) - {0}
    for value, row in got.items():
        x = values.numpy()[labels.numpy() == value].astype(np.float64)
        assert row["volume_mm3"] == pytest.approx(x.size * 27.0)
        assert row["mean"] == pytest.approx(x.mean())
        assert row["median"] == pytest.approx(np.median(x))
    assert set(spatial.region_statistics(labels.to(dev), TEMPLATE)[got.popitem()[0]]) == {
        "volume_mm3"
    }


def test_local_correlation_refusals() -> None:
    f = head(TEMPLATE)[0]
    with pytest.raises(ValueError, match="metric"):
        spatial.register_deformable(f, TEMPLATE, f, TEMPLATE, metric="ncc")
    with pytest.raises(ValueError, match="radius"):
        spatial.register_deformable(f, TEMPLATE, f, TEMPLATE, metric="local_correlation", radius=0)
    with pytest.raises(ValueError, match="fixed_mask"):
        spatial.register_deformable(f, TEMPLATE, f, TEMPLATE, fixed_mask=f > 0.1)
