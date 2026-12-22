"""Write ``degrade_vibration_axis_golden.npz``: the torch ``mechanical_vibration_2d`` with its
``axis`` option (gan_mri 589357abbd) on fixed inputs, with the uniforms it drew.

Run from the repository root:
``PYTHONPATH=<spectraMR>/src python tests/goldens/gen_degrade_vibration_axis_golden.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.infrastructure.physics.degradations._common import _generator
from spectramr.infrastructure.physics.degradations.catalogue.hardware_gradient import (
    mechanical_vibration_2d,
)
from spectramr.infrastructure.physics.per_sample_rng import per_sample_rand

SEED = 20261221
VOXEL = (5.0, 0.9, 1.2)
THETAS = (0.37, 1.0)

if __name__ == "__main__":
    rng = np.random.default_rng(43)
    x = (rng.standard_normal((3, 2, 14, 11)) + 1j * rng.standard_normal((3, 2, 14, 11))).astype(
        np.complex64
    )
    gen = _generator(torch.device("cpu"), SEED)
    refs = {"x": x, "voxel_mm": np.array(VOXEL)}
    refs["rand"] = per_sample_rand(3, 2, generator=gen, device="cpu").numpy().ravel()
    for axis in ("pe", "ro"):
        for theta in THETAS:
            y = mechanical_vibration_2d(
                torch.from_numpy(x), theta, SEED, voxel_mm=VOXEL, axis=axis, frequency_hz=37.0
            )
            refs[f"out__{axis}__{theta}"] = y.numpy()
    target = Path(__file__).with_name("degrade_vibration_axis_golden.npz")
    np.savez_compressed(target, **refs)
    print(f"{target}: {len(refs)} arrays")
