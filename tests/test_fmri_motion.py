"""``fmri.correct_motion`` recovers a known motion, and its parameters are the ones applied."""

import numpy as np
import pytest
import torch
from _spatial_device import device
from _spatial_phantom import DEVICES, affine, grid, head, surface_error, turn
from spectramr_io import spatial
from spectramr_io.fmri import correct_motion, framewise_displacement, motion_parameters
from spectramr_io.spatial.register import blurred

FINE = grid((92, 110, 92), (2.0, 2.0, 2.0))
SCAN = grid((56, 64, 40), (3.6, 3.6, 4.0))
TURNS = np.array([[0.03, -0.02, 0.01], [0.015, 0, 0.01], [0, 0, 0], [-0.02, 0.01, -0.03]])
SHIFTS = np.array([[1.5, -1, 2], [0.5, -0.4, 1], [0, 0, 0], [-1, 0.8, -1.5]])
MOVES = np.stack([affine(turn(w), t) for w, t in zip(TURNS, SHIFTS, strict=True)])


@pytest.fixture(scope="module")
def series():
    """A smooth head seen at four positions, with its own noise in every volume."""
    smooth, at = blurred(head(FINE)[0], FINE, 1.9)
    draw = torch.Generator().manual_seed(3)
    seen = [spatial.resample_to(smooth, at, SCAN, spatial.invert(m)) for m in MOVES]
    return torch.stack([v + 0.01 * torch.randn(SCAN.size, generator=draw) for v in seen], -1)


@pytest.mark.parametrize("where", DEVICES)
def test_a_known_motion_is_found_and_removed(series, where) -> None:
    x = series.to(device(where))
    got = correct_motion(x, SCAN, reference=2)
    assert max(surface_error(a, b) for a, b in zip(got.matrices, MOVES, strict=True)) < 0.25
    assert got.series.device == got.parameters.device == got.covered.device == x.device
    np.testing.assert_allclose(got.parameters[:, :3].cpu(), SHIFTS, atol=0.2)
    np.testing.assert_allclose(got.parameters[:, 3:].cpu(), TURNS, atol=0.004)
    assert torch.equal(got.series[..., 2], x[..., 2])
    assert 0.8 < float(got.covered.float().mean()) < 1
    assert bool((got.series[~got.covered] == 0).any(-1).all())
    change = [(v - v[..., 2:3])[got.covered].std() for v in (x, got.series)]
    assert change[1] < 0.35 * change[0]
    moved = framewise_displacement(got.parameters, angles="rad")
    want = framewise_displacement(torch.tensor(np.c_[SHIFTS, TURNS]), angles="rad")
    np.testing.assert_allclose(moved.cpu(), want, atol=0.4)


def test_the_middle_volume_is_the_default_and_one_volume_is_enough(series) -> None:
    got = correct_motion(series[..., 1:], SCAN)
    np.testing.assert_array_equal(got.matrices[1], np.eye(4))
    one = correct_motion(series[..., :1], SCAN)
    assert torch.equal(one.series, series[..., :1]) and bool(one.covered.all())
    assert float(one.parameters.abs().max()) == 0


def test_parameters_are_about_the_centre_of_the_grid() -> None:
    shifted = spatial.Grid(SCAN.size, affine(np.eye(3), (30, -20, 50)) @ SCAN.matrix)
    r, c = turn((0.4, -0.7, 0.2)), shifted.centre
    m = affine(r, np.array([1.0, 2, 3]) + c - r @ c)
    np.testing.assert_allclose(motion_parameters(m[None], shifted)[0], [1, 2, 3, 0.4, -0.7, 0.2])
    tiny = affine(turn((1e-9, 0, 0)), (0, 0, 0))
    np.testing.assert_allclose(motion_parameters(tiny[None], SCAN)[0, 3:], [1e-9, 0, 0], atol=1e-15)


@pytest.mark.parametrize(
    ("matrix", "match"),
    [
        (np.diag([1.1, 1, 1, 1]), "rigid"),
        (np.diag([-1.0, 1, 1, 1]), "rigid"),
        (affine(turn((3.1, 0, 0)), (0, 0, 0)), "170 degrees"),
        (np.full((4, 4), np.nan), "finite"),
    ],
)
def test_parameters_refuse_what_is_not_a_small_rigid_motion(matrix, match) -> None:
    with pytest.raises(ValueError, match=match):
        motion_parameters(matrix[None], SCAN)


def test_a_wrong_series_or_reference_is_refused(series) -> None:
    with pytest.raises(ValueError, match="floating-point"):
        correct_motion(series.long(), SCAN)
    with pytest.raises(ValueError, match="shape"):
        correct_motion(series.movedim(-1, 0), SCAN)
    with pytest.raises(ValueError, match="reference must be in"):
        correct_motion(series, SCAN, reference=4)


def test_a_head_that_lies_still_is_not_moved() -> None:
    """Mutual information turned the last volume by 0.2 mm or more. A brighter first volume must not
    matter either."""
    smooth, at = blurred(head(FINE)[0], FINE, 1.9)
    still = spatial.resample_to(smooth, at, SCAN, np.eye(4))
    draw = torch.Generator().manual_seed(5)
    gains = (1.5, 1.0, 0.95)
    x = torch.stack([g * still + 0.01 * torch.randn(SCAN.size, generator=draw) for g in gains], -1)
    got = correct_motion(x, SCAN, reference=0)
    assert max(surface_error(m, np.eye(4)) for m in got.matrices) < 0.06
