"""FSL's bvec convention against hand-worked directions. nibabel defines no FSL convention."""

import numpy as np
import pytest

pytest.importorskip("torch")
from _diffusion import rotation
from spectramr_io import diffusion
from spectramr_io.spatial.grid import Grid


@pytest.mark.parametrize(
    ("affine", "lps"),
    [
        # RAS identity (positive determinant): +x of FSL is patient right to left, so LPS +x;
        # +y is anterior, LPS -y.
        (np.eye(4), [[1, 0, 0], [0, -1, 0], [0, 0, 1]]),
        # Radiological storage (x to the left, negative determinant): no flip, x is again left.
        (np.diag([-2.0, 2, 2, 1]), [[1, 0, 0], [0, -1, 0], [0, 0, 1]]),
        # Coronal: voxel axes right, superior, anterior; determinant -1.
        (
            np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]),
            [[-1, 0, 0], [0, 0, 1], [0, -1, 0]],
        ),
    ],
)
def test_fsl_axes_in_patient_axes(affine, lps):
    grid = Grid.from_affine(affine, (8, 8, 8))
    np.testing.assert_allclose(diffusion.fsl_to_lps(np.eye(3), grid), lps, atol=1e-12)


@pytest.mark.parametrize("flip", [1.0, -1.0])
def test_round_trip_on_an_oblique_grid(flip):
    affine = np.eye(4)
    affine[:3, :3] = rotation(4) * np.array([0.9 * flip, 1.1, 2.0])
    grid = Grid.from_affine(affine, (8, 8, 8))
    g = np.random.default_rng(0).standard_normal((20, 3))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    there = diffusion.fsl_to_lps(g, grid)
    np.testing.assert_allclose(np.linalg.norm(there, axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(diffusion.lps_to_fsl(there, grid), g, atol=1e-12)
