"""``spatial.register`` and ``register_deformable`` recover a known motion."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _spatial_device import device
from _spatial_phantom import DEVICES, affine, grid, head, surface_error, turn
from spectramr_io import spatial
from spectramr_io.spatial.similarity import METRICS

FIXED = grid((56, 68, 60), (3.0, 3.0, 3.0))
MOVING = grid((72, 84, 36), (2.4, 2.4, 5.0))
MOVE = affine(turn((0.25, -0.2, 0.3)), (12, -8, 9))


def pair(dev, contrast="T2", move=MOVE):
    """A T1 head and one of ``contrast`` whose points are ``move`` away: ``moving(move(x))`` is
    ``fixed(x)``."""
    f = head(FIXED)[0]
    m = head(MOVING, contrast=contrast, transform=spatial.invert(move))[0]
    return f.to(dev), m.to(dev)


@pytest.mark.parametrize("where", DEVICES)
def test_rigid_across_contrasts_and_the_same_answer_twice(where) -> None:
    f, m = pair(device(where))
    got = spatial.register(f, FIXED, m, MOVING)
    assert surface_error(got.matrix, MOVE) < 0.5
    np.testing.assert_allclose(got.matrix[:3, :3] @ got.matrix[:3, :3].T, np.eye(3), atol=1e-9)
    assert got.overlap > 0.6
    again = spatial.register(f, FIXED, m, MOVING)
    np.testing.assert_array_equal(got.matrix, again.matrix)


@pytest.mark.parametrize("where", DEVICES)
def test_affine_from_a_rigid_start(where) -> None:
    move = affine(turn((0.1, 0.05, -0.1)) @ np.diag([1.06, 0.95, 1.03]), (4, 3, -5))
    f, m = pair(device(where), move=move)
    rigid = spatial.register(f, FIXED, m, MOVING)
    got = spatial.register(f, FIXED, m, MOVING, kind="affine", initial=rigid.matrix)
    assert surface_error(rigid.matrix, move) > 2
    assert surface_error(got.matrix, move) < 0.7
    assert got.similarity > rigid.similarity


def test_translation_only_and_mean_squares() -> None:
    move = affine(np.eye(3), (6, -4, 7))
    f, m = pair("cpu", "T1", move)
    got = spatial.register(f, FIXED, m, MOVING, kind="translation", metric="mean_squares")
    np.testing.assert_array_equal(got.matrix[:3, :3], np.eye(3))
    assert surface_error(got.matrix, move) < 0.3


def test_refusals() -> None:
    f, m = pair("cpu")
    far = affine(np.eye(3), (1000, 0, 0))
    with pytest.raises(ValueError, match="overlap"):
        spatial.register(f, FIXED, m, MOVING, initial=far)
    with pytest.raises(ValueError, match="kind must be"):
        spatial.register(f, FIXED, m, MOVING, kind="similarity")
    with pytest.raises(ValueError, match="metric must be"):
        spatial.register(f, FIXED, m, MOVING, metric="ncc")
    with pytest.raises(ValueError, match="its grid"):
        spatial.register(f, MOVING, m, MOVING)


def _field(at) -> torch.Tensor:
    """A smooth displacement of up to 4 mm."""
    index = np.stack(np.meshgrid(*[np.arange(n) for n in at.size], indexing="ij"), -1)
    x, y, z = np.moveaxis(at.points(index), -1, 0) / 40
    d = np.stack((np.sin(x + y), np.cos(y - z), np.sin(z + 0.5 * x))) * 4
    return torch.tensor(d * np.exp(-(x**2 + y**2 + z**2) / 4), dtype=torch.float32)


@pytest.mark.parametrize("where", DEVICES)
@pytest.mark.parametrize("axes", [(1, 1, 1), (-1, -1, 1)], ids=["plain", "flipped"])
def test_deformable_recovers_a_field_whatever_the_axes(where, axes) -> None:
    dev = device(where)
    at = grid(FIXED.size, FIXED.spacing, np.diag(axes))
    move = affine(turn((0.1, 0, 0.1)), (3, 0, -2))
    m = head(MOVING, transform=spatial.invert(move))[0].to(dev)
    true = _field(at).to(dev)
    f = spatial.resample_to(m, MOVING, at, move, displacement=true)
    got = spatial.register_deformable(f, at, m, MOVING, move, iterations=(60, 60, 30))
    laid = spatial.resample_to(m, MOVING, at, move, displacement=got)
    before = spatial.resample_to(m, MOVING, at, move)
    assert (laid - f).square().mean() < 0.05 * (before - f).square().mean()
    edge = f > 0.15
    assert (got - true).norm(dim=0)[edge].mean() < 0.6 * true.norm(dim=0)[edge].mean()
    assert spatial.jacobian(got, at).min() > 0


def test_jacobian_of_a_known_stretch() -> None:
    index = np.stack(np.meshgrid(*[np.arange(n) for n in FIXED.size], indexing="ij"), -1)
    p = torch.tensor(FIXED.points(index), dtype=torch.float32).movedim(-1, 0)
    d = p * torch.tensor([0.1, -0.2, 0.0])[:, None, None, None]
    torch.testing.assert_close(
        spatial.jacobian(d, FIXED), torch.full(FIXED.size, 1.1 * 0.8), atol=1e-4, rtol=0
    )


def test_intensity_matching_undoes_a_gain_curve() -> None:
    x = head(FIXED)[0]
    bent = (3 * x + 0.2) ** 1.5
    assert (spatial.match_intensities(bent, x) - x).abs().mean() < 0.02
    with pytest.raises(ValueError, match="points"):
        spatial.match_intensities(bent, x, points=0)


def test_correlation_ignores_gain_and_offset_and_its_slope_is_exact() -> None:
    draw = torch.Generator().manual_seed(0)
    fixed = torch.rand(40, generator=draw, dtype=torch.float64)
    moving = torch.rand(2, 40, generator=draw, dtype=torch.float64)
    inside = torch.rand(2, 40, generator=draw) > 0.2
    measure = METRICS["correlation"](fixed)
    value, slope = measure(moving, inside)
    want = [np.corrcoef(fixed[k], m[k])[0, 1] for m, k in zip(moving, inside, strict=True)]
    np.testing.assert_allclose(value, want, atol=1e-12)
    np.testing.assert_allclose(measure(3 * moving + 7, inside)[0], value, atol=1e-12)
    probe = moving.clone().requires_grad_()
    measure(probe, inside)[0].sum().backward()
    np.testing.assert_allclose(slope, probe.grad, atol=1e-12)
    for one in (measure, METRICS["correlation"](torch.full_like(fixed, 0.1))):
        flat, still = one(torch.full_like(moving, 0.1), inside)
        assert not flat.any() and not still.any()
