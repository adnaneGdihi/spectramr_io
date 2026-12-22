"""Write ``degrade_volume_perslice_golden.npz`` for ``test_degrade_volume_perslice.py`` from the
owner's per-slice volume path (``degradations/adapters.per_slice``) through
``apply_degradation(..., geometry=...)``. The owner folds in torch and runs the 2-D kernel; its
draws come from the same master seed, so none are recorded.

Run from the repository root with a spectraMR tree on ``PYTHONPATH``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.registry import apply_degradation

HERE = Path(__file__).parent
SEED = 20261222
THETA = 0.7
SHAPE = (2, 2, 3, 16, 12)
MODES = {"ms": AcquisitionMode.MULTISLICE_2D, "vol": AcquisitionMode.VOLUME_3D}
BOTH = ("radial_undersamp", "nyquist_ghost", "t2star_blur", "chemical_shift", "stimulated_echo")
MS_ONLY = (
    "cartesian_undersamp", "vd_undersamp", "vd_cartesian", "gibbs", "eddy", "partial_fourier",
    "iq_ghost", "fov_foldover", "tse_t2_blur", "t1_shot_blur", "cs_recon_artifacts",
    "recon_apodization", "zero_fill_interp",
)  # fmt: skip


def main() -> None:
    rng = np.random.default_rng(7)
    z = rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)
    z[..., 4:11, 3:9] += 3.0
    x = z.astype(np.complex64)
    fat = rng.uniform(0.0, 0.4, (SHAPE[0], 1, *SHAPE[2:])).astype(np.float32)
    out = {"x": x, "fat_fraction_map": fat, "seed": np.int64(SEED), "theta": np.float64(THETA)}

    def run(axis, mode, **kw):
        geom = AcquisitionGeometry(MODES[mode], None)
        return apply_degradation(
            axis, torch.from_numpy(x), THETA, SEED, geometry=geom, **kw
        ).numpy()

    for axis in (*BOTH, *MS_ONLY):
        for mode in ("ms", "vol") if axis in BOTH else ("ms",):
            out[f"{axis}__{mode}"] = run(axis, mode)
            print(axis, mode, float(np.abs(out[f"{axis}__{mode}"] - x).max()))
    for mode in ("ms", "vol"):
        out[f"fatmap__{mode}"] = run("chemical_shift", mode, fat_fraction_map=torch.from_numpy(fat))
    np.savez_compressed(HERE / "degrade_volume_perslice_golden.npz", **out)


if __name__ == "__main__":
    main()
