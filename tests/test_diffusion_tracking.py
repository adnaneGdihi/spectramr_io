"""Streamlines on planted fields: a straight bundle, a circle, a crossing, limits and the file."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _diffusion import DEVICES, device
from spectramr_io import diffusion
from spectramr_io.diffusion.sphere import harmonics, hemisphere
from spectramr_io.spatial.grid import Grid

AFFINE = np.array([[0, -2.0, 0, 10], [2.0, 0, 0, -5], [0, 0, 2.0, 3], [0, 0, 0, 1]])
SIZE = (32, 32, 5)


def circle(dev, grid):
    """One peak per voxel, tangent to circles about the voxel z axis through (15.5, 15.5), in
    LPS."""
    i, j = np.meshgrid(np.arange(32) - 15.5, np.arange(32) - 15.5, indexing="ij")
    r = np.hypot(i, j)
    field = np.zeros((1, 3, *SIZE))
    field[0, 0] = (-j / r)[..., None]
    field[0, 1] = (i / r)[..., None]
    axes = grid.matrix[:3, :3] / grid.spacing
    field = np.einsum("ij,kj...->ki...", axes, field)
    return torch.tensor(field, dtype=torch.float32, device=device(dev))


@pytest.mark.parametrize("dev", DEVICES)
def test_follows_a_circle(dev):
    grid = Grid.from_affine(AFFINE, SIZE)
    seeds = torch.tensor([[25.5, 15.5, 2.0]], device=device(dev))
    points, lengths = diffusion.track(circle(dev, grid), seeds, grid, step=0.5, max_length=40.0)
    assert lengths.tolist() == [len(points)] == [81]
    p = points.cpu().numpy()
    radius = np.hypot(p[:, 0] - 15.5, p[:, 1] - 15.5)
    assert abs(radius - 10).max() < 0.25  # Euler steps drift outward by about ds^2 / 2r each
    arc = np.linalg.norm(np.diff(p, axis=0), axis=1) * 2
    np.testing.assert_allclose(arc, 0.5, rtol=1e-5)


@pytest.mark.parametrize("dev", DEVICES)
def test_limits_stop_a_straight_bundle(dev):
    d = device(dev)
    field = torch.zeros(2, 3, *SIZE, device=d)
    field[0, 0] = 1.0
    grid = Grid(SIZE, np.eye(4))
    seeds = torch.tensor([[10.0, 8.0, 2.0]], device=d)
    points, _ = diffusion.track(field, seeds, grid, step=1.0)
    assert points[:, 0].tolist() == list(range(32))
    mask = torch.zeros(SIZE, dtype=torch.bool, device=d)
    mask[5:20] = True
    points, _ = diffusion.track(field, seeds, grid, step=1.0, mask=mask)
    assert points[:, 0].tolist() == list(range(5, 20))
    points, lengths = diffusion.track(field, seeds, grid, step=1.0, min_length=40.0)
    assert len(points) == 0 and len(lengths) == 0
    # A peak 60 degrees off from x = 15 on is past the turning limit.
    field[0, 0, 15:] = 0.5
    field[0, 1, 15:] = 0.866
    points, _ = diffusion.track(field, seeds, grid, step=1.0, max_angle=45.0)
    assert float(points[:, 0].max()) == 15.0
    with pytest.raises(ValueError, match="max_angle"):
        diffusion.track(field, seeds, grid, max_angle=90.0)


@pytest.mark.parametrize("dev", DEVICES)
def test_probabilistic_draws_repeat_and_follow_the_distribution(dev):
    d = device(dev)
    dirs = torch.tensor(hemisphere(2000), device=d)
    lobe = dirs[:, 0].abs() ** 8  # one population along x
    coef = torch.linalg.lstsq(harmonics(dirs, 8), lobe[:, None]).solution[:, 0].float()
    fod = coef[:, None, None, None].expand(-1, *SIZE).contiguous()
    grid = Grid(SIZE, np.eye(4))
    seeds = torch.tensor([[16.0, 16.0, 2.0]], device=d).expand(200, 3)

    def run(s):
        return diffusion.track_fod(fod, seeds, grid, seed=s, step=1.0, max_length=8.0)

    points, lengths = run(3)
    again, _ = run(3)
    assert torch.equal(points, again)
    other, _ = run(4)
    assert other.shape != points.shape or not torch.equal(other, points)
    ends = points[torch.cumsum(lengths, 0) - 1] - seeds[: len(lengths)]
    assert float((ends[:, 0].abs() / ends.norm(dim=1)).median()) > 0.9


def test_tck_reads_back_with_nibabel(tmp_path):
    nib = pytest.importorskip("nibabel")
    grid = Grid.from_affine(AFFINE, SIZE)
    points = np.array([[0, 0, 0], [1, 0, 0], [3, 4, 1], [3, 5, 1], [3, 6, 1.5]], float)
    diffusion.write_tck(tmp_path / "a.tck", points, [2, 3], grid)
    got = nib.streamlines.load(str(tmp_path / "a.tck")).streamlines
    assert [len(s) for s in got] == [2, 3]
    want = points @ AFFINE[:3, :3].T + AFFINE[:3, 3]
    np.testing.assert_allclose(np.concatenate(list(got)), want, atol=1e-5)
    with pytest.raises(ValueError, match="lengths"):
        diffusion.write_tck(tmp_path / "b.tck", points, [2, 2], grid)


def _world_grids():
    """The plain grid, one with x and y flipped, and one turned 30 degrees about z and tilted."""
    centre = np.array([20.0, -10.0, 5.0])

    def about(axes):
        m = np.eye(4)
        m[:3, :3] = axes
        m[:3, 3] = centre - axes @ ((np.array((32, 32, 9)) - 1) / 2)
        return Grid((32, 32, 9), m)

    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    tilt = np.array([[1, 0, 0], [0, np.cos(0.1), -np.sin(0.1)], [0, np.sin(0.1), np.cos(0.1)]])
    return (
        centre,
        about(2 * np.eye(3)),
        about(2 * np.diag([-1.0, -1.0, 1.0])),
        about(2 * turn @ tilt),
    )


def _index(grid, world, d):
    at = (world - grid.matrix[:3, 3]) @ np.linalg.inv(grid.matrix[:3, :3]).T
    return torch.tensor(at, dtype=torch.float32, device=d)[None]


def _voxel_centres(grid):
    i = np.stack(np.meshgrid(*[np.arange(n) for n in grid.size], indexing="ij"), -1)
    return grid.points(i)


@pytest.mark.parametrize("dev", DEVICES)
def test_oblique_and_flipped_grids_give_the_same_world_streamlines(dev):
    d = device(dev)
    centre, *grids = _world_grids()
    seed = centre + np.array([10.0, 0, 0])
    lines = []
    for grid in grids:
        r = _voxel_centres(grid) - centre
        tangent = np.stack([-r[..., 1], r[..., 0], np.zeros(grid.size)], 0)
        field = tangent / np.linalg.norm(tangent, axis=0).clip(1e-9)
        field = torch.tensor(field[None], dtype=torch.float32, device=d)
        p, _ = diffusion.track(field, _index(grid, seed, d), grid, step=0.5, max_length=12.0)
        lines.append(grid.points(p.cpu().numpy()))
    plain, flipped, oblique = lines
    assert np.ptp(plain[:, 1]) > 8  # the line runs through the seed along world y
    np.testing.assert_allclose(flipped, plain, atol=1e-4)
    np.testing.assert_allclose(oblique, plain, atol=0.25)


@pytest.mark.parametrize("dev", DEVICES)
def test_probabilistic_lines_do_not_depend_on_the_grid_axes(dev):
    d = device(dev)
    centre, *grids = _world_grids()
    dirs = torch.tensor(hemisphere(2000), device=d)
    along = torch.tensor([0.6, 0.8, 0.0], dtype=torch.float64, device=d)
    lobe = (dirs @ along).abs() ** 8
    coef = torch.linalg.lstsq(harmonics(dirs, 8), lobe[:, None]).solution[:, 0].float()
    lines = []
    for grid in grids:
        fod = coef[:, None, None, None].expand(-1, *grid.size).contiguous()
        start = _index(grid, centre, d).expand(20, 3)
        p, _ = diffusion.track_fod(fod, start, grid, seed=1, step=1.0, max_length=6.0)
        lines.append(grid.points(p.cpu().numpy()))
    np.testing.assert_allclose(lines[1], lines[0], atol=1e-4)
    np.testing.assert_allclose(lines[2], lines[0], atol=1e-4)
