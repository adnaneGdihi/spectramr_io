"""The reader of solver fields against fields known in closed form. SIMULATED data."""

from typing import Any

import numpy as np
import pytest
import torch
from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.scanner_fields import positions
from spectramr_io.solver_maps import solver_maps

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
WHERE: dict[str, Any] = {
    "cells": (16, 24),
    "matrix": (8, 12),
    "fov_mm": (160.0, 240.0),
    "offset_mm": 7.0,
}


def _linear(x, y, z):
    """Trilinear interpolation is exact for these."""
    return np.stack(
        [(3 + 0.01 * x) + 1j * (0.02 * y - 0.01 * z), (1 - 0.01 * y) * (1 + 0.5j) + 0.005j * z]
    )


def _file(path, field_t=7.0, **change):
    x, y, z = np.linspace(-130, 130, 27), np.linspace(-90, 90, 19), np.linspace(-20, 20, 5)
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    content: dict[str, Any] = {
        "frequency_mhz": GAMMA_HZ_PER_T * 1e-6 * field_t, "x_mm": x, "y_mm": y, "z_mm": z,
        "b1_minus": 1e-6 * _linear(xx, yy, zz), "b1_plus": (2 + 0.01 * xx) * 1j,
    } | change  # fmt: skip
    np.savez(path, **{k: v for k, v in content.items() if v is not None})
    return path


@pytest.mark.parametrize("device", DEVICES)
def test_the_maps_are_the_fields_at_the_cells(tmp_path, device):
    where = positions(**WHERE, device=device)
    maps, b1 = solver_maps(_file(tmp_path / "f.npz"), where, field_t=7.0)
    want = _linear(*where.cpu().numpy())
    want = want / np.sqrt((np.abs(want) ** 2).sum(0)).mean()
    assert maps.dtype == torch.complex64 and maps.device.type == device
    np.testing.assert_allclose(maps.cpu().numpy(), want, rtol=1e-6)
    size = 2 + 0.01 * where[0].cpu().numpy()
    np.testing.assert_allclose(b1.cpu().numpy(), size / size.mean(), rtol=1e-6)
    turned, none = solver_maps(
        _file(tmp_path / "g.npz", b1_plus=None), where, field_t=7.0, conjugate=True
    )
    assert none is None
    np.testing.assert_allclose(turned.cpu().numpy(), want.conj(), rtol=1e-6)


@pytest.mark.parametrize(
    ("change", "field", "words"),
    [
        ({}, 3.0, "MHz"),
        ({"b1_minus": None}, 7.0, "no b1_minus"),
        ({"x_mm": np.geomspace(1, 200, 27)}, 7.0, "even steps"),
        ({"x_mm": np.linspace(-50, 50, 27)}, 7.0, "beyond the solved volume"),
        ({"b1_minus": np.ones((2, 5, 19, 27))}, 7.0, "complex and finite"),
        ({"b1_minus": np.full((2, 5, 19, 27), np.nan * 1j)}, 7.0, "complex and finite"),
        ({"b1_minus": np.zeros((2, 5, 19, 27), complex)}, 7.0, "0 all over"),
        ({"b1_minus": np.ones((2, 5, 27, 19), complex)}, 7.0, "must be"),
    ],
)
def test_a_file_that_does_not_fit_is_refused(tmp_path, change, field, words):
    path = _file(tmp_path / "f.npz", 7.0, **change)
    with pytest.raises(ValueError, match=words):
        solver_maps(path, positions(**WHERE), field_t=field)
