"""``spatial.resample_to``, grids and transform files, held against SimpleITK."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _spatial_device import device
from _spatial_phantom import DEVICES, affine, grid, turn
from spectramr_io import spatial

GRID = grid((24, 20, 12), (1.6, 1.6, 5.0), turn((0.1, 0.2, -0.3)))
REF = grid((26, 28, 22), (1.3, 1.2, 2.0), turn((-0.2, 0.0, 0.1)))
MOVE = affine(turn((0.05, -0.1, 0.2)) @ np.diag([1.05, 0.95, 1.02]), (2, -1, 3))
IMAGE = torch.tensor(np.random.default_rng(0).normal(size=GRID.size), dtype=torch.float32)


def itk_image(sitk, x, at):
    out = sitk.GetImageFromArray(np.ascontiguousarray(np.asarray(x).transpose(2, 1, 0)))
    f = at.floats()
    out.SetOrigin(f[3:6])
    out.SetSpacing(f[6:9])
    out.SetDirection(f[9:])
    return out


@pytest.mark.parametrize("where", DEVICES)
@pytest.mark.parametrize("default", [0.0, -3.0])
@pytest.mark.parametrize("how", ["linear", "nearest", "bspline"])
def test_matches_simpleitk_through_an_oblique_affine(tmp_path, where, default, how) -> None:
    sitk = pytest.importorskip("SimpleITK")
    dev = device(where)
    kinds = {
        "linear": sitk.sitkLinear,
        "nearest": sitk.sitkNearestNeighbor,
        "bspline": sitk.sitkBSpline,
    }
    spatial.save_transform(tmp_path / "t.tfm", MOVE)
    want = sitk.Resample(
        itk_image(sitk, IMAGE, GRID), itk_image(sitk, np.zeros(REF.size, "f4"), REF),
        sitk.ReadTransform(str(tmp_path / "t.tfm")), kinds[how], default,
    )  # fmt: skip
    got = spatial.resample_to(IMAGE.to(dev), GRID, REF, MOVE, interpolation=how, default=default)
    assert got.device.type == where
    want = sitk.GetArrayFromImage(want).transpose(2, 1, 0)
    assert 0.1 < (want != default).mean() < 0.9
    np.testing.assert_allclose(got.cpu().numpy(), want, atol=2e-6)


@pytest.mark.parametrize("where", DEVICES)
@pytest.mark.parametrize("how", ["linear", "nearest"])
def test_a_displacement_moves_the_reference_point_first(where, how) -> None:
    dev = device(where)
    shift = np.array([1.5, -2.0, 0.7])
    field = torch.tensor(shift, dtype=torch.float32, device=dev)[:, None, None, None]
    got = spatial.resample_to(
        IMAGE.to(dev), GRID, REF, MOVE, displacement=field.expand(3, *REF.size),
        interpolation=how, default=-3.0,
    )  # fmt: skip
    both = spatial.compose(affine(np.eye(3), shift), MOVE)
    want = spatial.resample_to(IMAGE.to(dev), GRID, REF, both, interpolation=how, default=-3.0)
    assert ((got - want).abs() > 1e-3).float().mean() < 1e-3


def test_leading_axes_are_kept_and_labels_survive() -> None:
    x = torch.randint(0, 5, (2, 3, *GRID.size)).float()
    out = spatial.resample_to(x, GRID, REF, MOVE, interpolation="nearest")
    assert out.shape == (2, 3, *REF.size)
    assert set(out.unique().tolist()) <= {0.0, 1.0, 2.0, 3.0, 4.0}
    assert torch.equal(
        out[1, 2], spatial.resample_to(x[1, 2], GRID, REF, MOVE, interpolation="nearest")
    )


def test_transforms_combine_invert_and_survive_a_file(tmp_path) -> None:
    other = affine(turn((0.3, 0, 0)), (0, 5, 0))
    np.testing.assert_allclose(spatial.compose(MOVE, other), other @ MOVE)
    np.testing.assert_allclose(spatial.compose(MOVE, spatial.invert(MOVE)), np.eye(4), atol=1e-12)
    spatial.save_transform(tmp_path / "t.txt", MOVE)
    np.testing.assert_array_equal(spatial.load_transform(tmp_path / "t.txt"), MOVE)


def test_the_centre_of_an_itk_file_is_folded_in(tmp_path) -> None:
    sitk = pytest.importorskip("SimpleITK")
    t = sitk.AffineTransform(3)
    t.SetMatrix(MOVE[:3, :3].ravel())
    t.SetCenter((10, -20, 5))
    t.SetTranslation((1, 2, 3))
    sitk.WriteTransform(t, str(tmp_path / "c.tfm"))
    m = spatial.load_transform(tmp_path / "c.tfm")
    p = np.array([3.0, 4.0, -7.0])
    np.testing.assert_allclose(m[:3, :3] @ p + m[:3, 3], t.TransformPoint(p), atol=1e-12)
    sitk.WriteTransform(sitk.Euler3DTransform(), str(tmp_path / "e.tfm"))
    with pytest.raises(ValueError, match="only one affine"):
        spatial.load_transform(tmp_path / "e.tfm")


def test_a_grid_keeps_its_affine_and_its_centre() -> None:
    ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ GRID.matrix
    g = spatial.Grid.from_affine(ras, GRID.size)
    np.testing.assert_allclose(g.affine, ras)
    fine = GRID.with_spacing(1.0)
    np.testing.assert_allclose(fine.spacing, 1.0)
    np.testing.assert_allclose(fine.centre, GRID.centre, atol=1e-9)
    assert fine.size == (38, 32, 60)


def test_wrong_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="its grid"):
        spatial.resample_to(IMAGE, REF, GRID)
    with pytest.raises(ValueError, match="last row"):
        spatial.resample_to(IMAGE, GRID, REF, np.ones((4, 4)))
    with pytest.raises(ValueError, match="displacement must be"):
        spatial.resample_to(IMAGE, GRID, REF, displacement=torch.zeros(3, 2, 2, 2))
    with pytest.raises(ValueError, match="free positions"):
        spatial.resample_to(
            IMAGE, GRID, REF, displacement=torch.zeros(3, *REF.size), interpolation="bspline"
        )
    with pytest.raises(ValueError, match="floating-point"):
        spatial.resample_to(IMAGE.int(), GRID, REF)
    with pytest.raises(ValueError, match="finite"):
        spatial.resample_to(IMAGE, GRID, REF, default=float("nan"))
    with pytest.raises(ValueError, match="spacing must be positive"):
        GRID.with_spacing(0)
