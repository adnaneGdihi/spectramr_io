"""The solids of a patient's scene: the CPU sampler against closed forms in float64, and the CUDA kernel against the CPU."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from spectramr_io import gpu
from spectramr_io.patient_twin import PatientSpec, build_slices, launch

HEAD, CONSTRAINT, MOST = 5, 11, 5
N, STEP = 64, 1.0
TABLE = build_slices(
    PatientSpec("brain", "healthy", 0), 8, (224.0, 224.0), 3.0, 1, [{}], op="test"
)[0][0]["table"]


def scene(kind: int, params: list[float], z: float) -> dict:
    """Tissue 1 where the constraint holds, on a grid of ``N`` by ``N`` cells of ``STEP`` mm about the middle."""
    row = np.zeros(HEAD + CONSTRAINT * MOST)
    row[:HEAD] = [1.0, -1.0, 2.0**32 - 1, 2.0**32 - 1, 1.0]
    row[HEAD : HEAD + 1 + len(params)] = [kind, *params]
    # As large as that of a patient; without a lesion the label, column 5, is the number of the tissue.
    table = np.zeros_like(TABLE).reshape(-1, 7)
    table[:, 5] = np.arange(len(table)) % 256
    return {
        "rows": row, "warp": np.zeros(6), "table": table.reshape(-1), "cells": (N, N), "step": (STEP, STEP),
        "origin": (-N * STEP / 2, -N * STEP / 2), "z": z,
    }  # fmt: skip


def turned(p, v):
    c, a, q, out = np.array(v[:3]), np.array(v[3:6]), np.array(v[6:9]), v[9]
    x, y, z = q
    w = np.sqrt(1 - q @ q)
    m = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip
    return (
        ((((p - c) @ m) / a) ** 2).sum(-1) <= 1
        if out == 0
        else ((((p - c) @ m) / a) ** 2).sum(-1) > 1
    )


def rod(p, v):
    a, b, (r0, r1) = np.array(v[:3]), np.array(v[3:6]), v[6:8]
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * (b - a), axis=-1) <= r0 + t * (r1 - r0)


def loft(p, v):
    w = (p[..., 2] - v[2]) / 100
    ax, ay = v[3] * (1 + v[5] * w + v[6] * w**2), v[4] * (1 + v[7] * w + v[8] * w**2)
    return np.abs((p[..., 0] - v[0]) / ax) ** v[9] + np.abs((p[..., 1] - v[1]) / ay) ** v[9] <= 1


def plane(p, v):
    return p @ np.array(v[:3]) <= v[3]


CASES = {
    "turned": (6, [2.0, -3.0, 4.0, 14.0, 20.0, 27.0, 0.3, -0.4, 0.2, 0.0], turned),
    "outside": (6, [2.0, -3.0, 4.0, 14.0, 20.0, 27.0, 0.3, -0.4, 0.2, 1.0], turned),
    "rod": (7, [-15.0, -10.0, -20.0, 12.0, 14.0, 30.0, 9.0, 4.0], rod),
    "loft": (8, [1.0, 2.0, -5.0, 24.0, 16.0, 0.4, -1.5, -0.3, 0.8, 2.6], loft),
    "plane": (9, [0.36, -0.48, 0.8, 5.0], plane),
}


@pytest.mark.parametrize("z", [-12.3, 0.0, 17.7])
@pytest.mark.parametrize("name", CASES)
def test_the_sampler_holds_what_the_formula_says(name, z):
    kind, params, formula = CASES[name]
    at = -N * STEP / 2 + (np.arange(N) + 0.5) * STEP
    y, x = np.meshgrid(at, at, indexing="ij")
    want = formula(np.stack([x, y, np.full_like(x, z)], -1), params)
    labels = launch([scene(kind, params, z)], torch.device("cpu"))[1][0].numpy()
    assert 0 < want.sum() < want.size
    np.testing.assert_array_equal(labels == 1, want)


@pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA build and a GPU"
)
@pytest.mark.parametrize("name", CASES)
def test_the_kernel_samples_as_the_host_does(name):
    kind, params, _ = CASES[name]
    built = [scene(kind, params, z) for z in (-12.3, 0.0, 17.7)]
    host = launch(built, torch.device("cpu"))[1]
    device = launch(built, torch.device("cuda"))[1].cpu()
    # Only the power of a loft goes through the libm of the device.
    assert (host != device).float().mean() <= (1e-4 if name == "loft" else 0.0)
