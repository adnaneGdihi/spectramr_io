"""Write ``degrade_volume_image_golden.npz`` for ``test_degrade_volume_image.py`` from the owner's
3-D torch path (``catalogue/sequence_fov.py``, ``sequence_tse.py``, ``sequence_t1.py``,
``recon_cs.py``). For CS the owner's own mask is recorded, replayed from its seeded generator.

Run from the repository root with a spectraMR tree on ``PYTHONPATH``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.infrastructure.physics.degradations._common import _generator
from spectramr.infrastructure.physics.degradations.blocks.kspace_masks_3d import cartesian_mask_3d
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
    LineOrder,
)
from spectramr.infrastructure.physics.degradations.registry import apply_degradation

HERE = Path(__file__).parent
SEED = 20261223
SHAPES = {"even": (2, 2, 6, 10, 8), "odd": (2, 2, 7, 9, 7)}
THETAS = (0.35, 1.0)
# (options, geometry line_order)
CASES = {
    "fov_foldover": [({"axes": a}, "linear") for a in ("pe", "slice", "both")]
    + [({"max_reduction": 0.8}, "linear")],
    "tse_t2_blur": [
        ({}, "linear"),
        ({}, "centric"),
        ({}, "kz_inner"),
        ({"order": "centric", "etl": 4}, "linear"),
    ],
    "t1_shot_blur": [
        ({}, "linear"),
        ({}, "centric"),
        ({}, "kz_inner"),
        ({"order": "linear", "tr_ro_ms": 5.0, "fa_deg": 12.0}, "centric"),
    ],
    "cs_recon_artifacts": [
        ({}, "linear"),
        ({"iterations": 4, "wavelet_levels": 1}, "linear"),
        ({"iterations": 3, "wavelet_levels": 3, "center_fraction": 0.3}, "linear"),
        ({"iterations": 2, "wavelet_levels": 0, "r_max": 3.0}, "linear"),
    ],
}


def lines(shape, theta, kw):
    """The outer lines of the owner's one (kz, ky) mask per call."""
    step = 2 ** kw.get("wavelet_levels", 2)
    d, h = (-(-n // step) * step for n in shape[2:4])
    cf = kw.get("center_fraction", 0.08)
    acs = (max(1, int(cf * d)), max(1, int(cf * h)))
    r = 1.0 + (kw.get("r_max", 6.0) - 1.0) * theta
    mask = cartesian_mask_3d(
        d, h, r, acs=acs, density="variable", generator=_generator(torch.device("cpu"), SEED)
    ).numpy()
    block = np.zeros((d, h), bool)
    z0, y0 = d // 2 - acs[0] // 2, h // 2 - acs[1] // 2
    block[z0 : z0 + acs[0], y0 : y0 + acs[1]] = True
    return np.flatnonzero(mask.ravel() & ~block.ravel()).astype(np.float32)


def main() -> None:
    rng = np.random.default_rng(11)
    out = {"seed": np.int64(SEED)}
    names = []
    for sid, shape in SHAPES.items():
        z = 0.02 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        z[..., 1:5, 2:7, 2:6] += 3.0 + rng.standard_normal((4, 5, 4))
        x = z.astype(np.complex64)
        out[f"x_{sid}"] = x
        for axis, variants in CASES.items():
            for i, (kw, order) in enumerate(variants):
                geom = AcquisitionGeometry(
                    AcquisitionMode.VOLUME_3D, None, line_order=LineOrder(order)
                )
                for theta in THETAS:
                    for dtype in ("complex", "real"):
                        key = f"{axis}|{sid}|{i}|{theta}|{dtype}"
                        v = torch.from_numpy(x.copy() if dtype == "complex" else x.real.copy())
                        y = apply_degradation(axis, v, theta, SEED, geometry=geom, **kw)
                        out[f"y|{key}"] = y.numpy()
                        if axis == "cs_recon_artifacts":
                            out[f"d|{key}|lines"] = lines(shape, theta, kw)
                        names.append(key)
                        print(key, y.dtype, float((y - v).abs().max()))
    out["cases"] = np.array(names)
    out["options"] = np.array(repr(CASES))
    np.savez_compressed(HERE / "degrade_volume_image_golden.npz", **out)


if __name__ == "__main__":
    main()
