"""``cleanup.deface`` clears the face and no brain; ``correct_diffusion`` undoes known transforms."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _spatial_device import device
from _spatial_phantom import DEVICES, affine, grid, head, surface_error, turn
from spectramr_io import spatial
from spectramr_io.cleanup import correct_diffusion, deface, rotate_bvecs
from spectramr_io.spatial.register import blurred

AT = grid((64, 80, 64), (2.8, 2.8, 3.0))


@pytest.mark.parametrize("where", DEVICES)
def test_deface_clears_the_front_and_below_only(where) -> None:
    dev = device(where)
    image, brain = head(AT)
    got = deface(image.to(dev), AT, brain.to(dev))
    removed = got.removed.cpu()
    assert not (removed & brain).any()
    points = torch.tensor(
        AT.points(np.stack(np.meshgrid(*map(np.arange, AT.size), indexing="ij"), -1))
    )
    face = (points[..., 1] < -80) & (points[..., 2] < -45)  # LPS: far forward and low
    assert removed[face].all()
    assert not removed[points[..., 1] > -40].any()  # nothing behind the face
    assert (got.image.cpu()[removed] == 0).all()
    assert torch.equal(got.image.cpu()[~removed], image[~removed])
    series = deface(torch.stack((image, image)).to(dev), AT, brain.to(dev), fill=-1)
    assert (series.image[1][got.removed] == -1).all()


def test_deface_without_a_mask_and_refusals() -> None:
    image, brain = head(AT)
    assert not (deface(image, AT).removed & brain).any()
    with pytest.raises(ValueError, match="empty"):
        deface(image, AT, brain & False)
    with pytest.raises(ValueError, match="boolean"):
        deface(image, AT, image)
    with pytest.raises(ValueError, match="angle_deg"):
        deface(image, AT, brain, angle_deg=90)


def series():
    """A b=0 volume and two weighted ones, moved and stretched along the phase-encode axis."""
    moves = [
        np.eye(4),
        affine(turn((0.05, -0.03, 0.08)), (3, -2, 2)),
        affine(turn((-0.04, 0.02, -0.05)) @ np.diag([1.0, 1.05, 1.0]), (-2, 3, -1)),
    ]
    vols = [
        head(AT, contrast=c, transform=spatial.invert(m))[0]
        for c, m in zip(("T2", "T1", "T1"), moves, strict=True)
    ]
    return torch.stack(vols), moves


@pytest.mark.parametrize("where", DEVICES)
def test_diffusion_series_and_directions(where) -> None:
    data, moves = series()
    bvecs = np.array([[0, 0, 0], [1, 0, 0], [0, 0.6, 0.8]], dtype=float)
    got = correct_diffusion(data.to(device(where)), AT, [0, 1000, 1000], bvecs)
    for found, move in zip(got.matrices[1:], moves[1:], strict=True):
        assert surface_error(found, move) < 1.0
    truth = rotate_bvecs(bvecs, np.stack(moves))
    assert np.abs(got.bvecs - truth).max() < 0.01
    assert np.abs(got.bvecs - bvecs).max() > 0.05
    np.testing.assert_allclose(np.linalg.norm(got.bvecs[1:], axis=1), 1)
    assert torch.equal(got.series[0].cpu(), data[0])


def test_rotate_bvecs_turns_back_and_refusals() -> None:
    r = turn((0, 0, np.pi / 2))
    # A head turned 90 degrees about z: the scanner's y is the head's x.
    out = rotate_bvecs([[0, 1, 0]], affine(r, (5, 6, 7))[None])
    np.testing.assert_allclose(out, [[1, 0, 0]], atol=1e-12)
    data = torch.zeros((2, 8, 8, 8))
    small = grid((8, 8, 8), (1, 1, 1))
    with pytest.raises(ValueError, match="b-value"):
        correct_diffusion(data, small, [1000, 1000], np.zeros((2, 3)))
    with pytest.raises(ValueError, match="bvals"):
        correct_diffusion(data, small, [0], np.zeros((2, 3)))
    with pytest.raises(ValueError, match="kind"):
        correct_diffusion(data, small, [0, 1000], np.zeros((2, 3)), kind="quadratic")


def test_a_still_volume_of_a_cut_head_is_not_stretched() -> None:
    """Without a margin at the faces that cut the head, the fit was 1.7 to 2 mm off."""
    fine, scan = grid((92, 110, 92), (2.0, 2.0, 2.0)), grid((56, 64, 40), (3.6, 3.6, 4.0))
    draw = torch.Generator().manual_seed(1)
    still = []
    for contrast in ("T2", "T1"):
        smooth = blurred(head(fine, contrast=contrast)[0], fine, 1.9)
        seen = spatial.resample_to(*smooth, scan, np.eye(4))
        still.append(seen + 0.02 * torch.randn(scan.size, generator=draw))
    got = correct_diffusion(torch.stack(still), scan, [0, 1000], [[0, 0, 0], [1, 0, 0]])
    assert surface_error(got.matrices[1], np.eye(4)) < 0.7
