"""The mask tools against scipy, and the brain mask of a made-up head."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _spatial_device import device
from _spatial_phantom import DEVICES, affine, dice, grid, head
from spectramr_io import spatial
from spectramr_io.spatial.brain import _filled_surface, sphere

nd = pytest.importorskip("scipy.ndimage")
SPACING, MM = (1.0, 1.5, 2.0), 3.2


def _shapes():
    rng = np.random.default_rng(0)
    smooth = nd.gaussian_filter(rng.normal(size=(30, 27, 18)), 1.2)
    return {"blobs": smooth > 0.03, "sponge": rng.random((30, 27, 18)) < 0.31, "one": smooth > 9}


def _near(x, mm):
    return nd.distance_transform_edt(~x, sampling=SPACING) <= mm if x.any() else x


@pytest.mark.parametrize("where", DEVICES)
@pytest.mark.parametrize("shape", ["blobs", "sponge", "one"])
def test_equal_to_scipy(where, shape) -> None:
    dev = device(where)
    a = _shapes()[shape].copy()
    if shape == "one":
        a[3, 4, 5] = True
    x = torch.tensor(a, device=dev)
    wide = np.pad(a, 9)
    closed = ~_near(~_near(wide, MM), MM)[9:-9, 9:-9, 9:-9]
    label, _ = nd.label(a)
    want = {
        "grow": (spatial.grow(x, SPACING, MM), _near(a, MM)),
        "shrink": (spatial.shrink(x, SPACING, MM), ~_near(~a, MM)),
        "open": (spatial.open_mask(x, SPACING, MM), _near(~_near(~a, MM), MM)),
        "close": (spatial.close_mask(x, SPACING, MM), closed),
        "holes": (spatial.fill_holes(x), nd.binary_fill_holes(a)),
        "largest": (spatial.largest_component(x), label == np.bincount(label.ravel())[1:].argmax() + 1),
    }  # fmt: skip
    for name, (got, right) in want.items():
        assert got.device.type == where
        np.testing.assert_array_equal(got.cpu().numpy(), right, err_msg=name)


def test_an_empty_mask_stays_empty_and_wrong_ones_are_refused() -> None:
    none = torch.zeros(4, 5, 6, dtype=torch.bool)
    for f in (spatial.largest_component, spatial.fill_holes):
        assert not f(none).any()
    with pytest.raises(ValueError, match="boolean"):
        spatial.fill_holes(none.float())
    with pytest.raises(ValueError, match="radius"):
        spatial.grow(none, SPACING, -1)


def test_the_sphere_is_closed_and_points_outwards() -> None:
    v, tri, near, faces = sphere(3)
    assert len(v) == 642 and len(tri) == 1280
    assert ((near == len(v)).sum(), (faces == len(tri)).sum()) == (12, 12)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1)
    a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    assert (np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c) > 0).all()
    volume = np.einsum("ij,ij->", np.cross(a, b), c) / 6
    assert abs(volume - 4 * np.pi / 3) < 0.05


@pytest.mark.parametrize("where", DEVICES)
@pytest.mark.parametrize("spacing", [(2.0, 2.0, 2.0), (1.6, 1.6, 5.0)], ids=["iso", "thick"])
def test_brain_mask_of_a_head(where, spacing) -> None:
    dev = device(where)
    size = tuple(int(n / s) for n, s in zip((160, 200, 176), spacing, strict=True))
    at = grid(size, spacing)
    image, brain = head(at, transform=affine(np.eye(3), (4, -6, 3)))
    got = spatial.brain_mask(image.to(dev), at)
    assert (got.dtype, got.device.type) == (torch.bool, where)
    assert dice(got.cpu(), brain) > 0.94
    assert torch.equal(got, spatial.brain_mask(image.to(dev), at))
    small = spatial.brain_mask(image.to(dev) * 1000, at)
    assert dice(small.cpu(), got.cpu()) > 0.99  # the scale of the image does not matter


@pytest.mark.parametrize("where", DEVICES)
@pytest.mark.parametrize("spacing", [1.6, 2.4])
def test_the_brain_mask_stays_out_of_the_neck(where, spacing) -> None:
    dev = device(where)
    axes = np.array([[0.0, 0, 1], [1, 0, 0], [0, -1, 0]])  # the second axis points down
    size = tuple(int(n / spacing) for n in (200, 260, 170))
    at = grid(size, (spacing,) * 3, axes)
    raised = affine(np.eye(3), (0, 0, -45))
    image, brain = head(at, transform=raised)
    p = at.points(np.stack(np.meshgrid(*[np.arange(n) for n in size], indexing="ij"), -1))
    neck = (np.hypot(p[..., 0] / 55, p[..., 1] / 62) < 1) & (p[..., 2] < -10) & ~brain.numpy()
    image = torch.where(torch.tensor(neck), 0.75, image)
    got = spatial.brain_mask(image.to(dev), at).cpu()
    low = torch.tensor(p[..., 2] < 45 + 80 - 150 - 6)  # the surface settles just past the cut
    assert not (got & low).any() and dice(got, brain) > 0.9
    assert (spatial.brain_mask(image.to(dev), at, height_mm=None).cpu() & low).any()


def test_a_surface_far_larger_than_the_volume_is_drawn_in_bounded_memory() -> None:
    v, tri, *_ = (torch.as_tensor(a) for a in sphere(1))
    v = v.float() * 6 + 10
    v[0] = torch.tensor([400.0, 10.0, 10.0])  # one vertex ran away
    got = _filled_surface(v, tri, torch.ones(3), (20, 20, 20))
    assert got[10, 10, 10] and not got[0, 0, 0]


def test_brain_mask_refusals() -> None:
    at = grid((8, 8, 8), (2.0, 2.0, 2.0))
    with pytest.raises(ValueError, match="no head"):
        spatial.brain_mask(torch.zeros(8, 8, 8), at)
    with pytest.raises(ValueError, match="threshold"):
        spatial.brain_mask(torch.zeros(8, 8, 8), at, threshold=1.0)
    with pytest.raises(ValueError, match="height_mm"):
        spatial.brain_mask(torch.zeros(8, 8, 8), at, height_mm=0.0)
