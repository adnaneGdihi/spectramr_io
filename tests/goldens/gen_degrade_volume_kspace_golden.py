"""Write ``degrade_volume_kspace_golden.npz`` for ``test_degrade_volume_kspace.py`` from the owner's
3-D torch path (``degradations/volume/*``, ``catalogue/recon_kspace.py``). For the random axes the
owner's own draws are recorded, replayed from the owner's seeded generator.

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
)
from spectramr.infrastructure.physics.degradations.registry import apply_degradation
from spectramr.infrastructure.physics.per_sample_rng import per_sample_rand, per_sample_randn

HERE = Path(__file__).parent
SEED = 20261222
SHAPES = {"even": (2, 2, 6, 10, 8), "odd": (2, 2, 7, 9, 7)}
THETAS = (0.35, 1.0)
CPU = torch.device("cpu")
CASES = {
    "gibbs": [{}],
    "recon_apodization": [{}, {"window": "hann"}, {"window": "fermi", "max_strength": 0.5}],
    "zero_fill_interp": [{}],
    "partial_fourier": [{"axis": a} for a in ("ky", "kz", "ky+kz", "kx")],
    "cartesian_undersamp": [{}, {"center_fraction": 0.3}],
    "vd_cartesian": [{}],
    "vd_undersamp": [{}],
    "eddy": [{}],
    "iq_ghost": [{}],
}


def draws(axis, shape, theta, kw):
    """The owner's draws of one call, per sample, under the native draw names."""
    b, _, d, h, w = shape
    g = _generator(CPU, SEED)
    if axis in ("cartesian_undersamp", "vd_cartesian"):
        cf = kw.get("center_fraction", 0.08)
        acs = (max(1, int(d * cf)), max(1, int(h * cf)))
        density = "uniform" if axis == "cartesian_undersamp" else "variable"
        block = np.zeros((d, h), bool)
        z0, y0 = d // 2 - acs[0] // 2, h // 2 - acs[1] // 2
        block[z0 : z0 + acs[0], y0 : y0 + acs[1]] = True
        free = np.flatnonzero(~block.ravel())
        out = []
        for _ in range(b):
            m = cartesian_mask_3d(
                d, h, 1.0 + 7.0 * theta, acs=acs, density=density, generator=g
            ).numpy()
            kept = np.flatnonzero(m.ravel() & ~block.ravel())
            if axis == "vd_cartesian":
                out.append(kept)
            else:  # positions in the free pool, the kept ones first
                pos = np.searchsorted(free, kept)
                out.append(np.concatenate([pos, np.setdiff1d(np.arange(free.size), pos)]))
        return ("lines" if axis == "vd_cartesian" else "perm"), np.concatenate(out)
    if axis == "vd_undersamp":
        return "rand", per_sample_rand(b, d, h, w, generator=g).numpy().ravel()
    if axis == "eddy":
        return "randn", per_sample_randn(b, 4, generator=g, device=CPU).numpy().ravel()
    if axis == "iq_ghost":
        return "rand", torch.rand(2, generator=g).numpy()
    return None, None


def main() -> None:
    rng = np.random.default_rng(7)
    out = {"seed": np.int64(SEED)}
    names = []
    for sid, shape in SHAPES.items():
        z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        z[..., 2:7, 2:6] += 3.0
        x = z.astype(np.complex64)
        out[f"x_{sid}"] = x
        geom = AcquisitionGeometry(AcquisitionMode.VOLUME_3D, None)
        for axis, variants in CASES.items():
            for i, kw in enumerate(variants):
                for theta in THETAS:
                    key = f"{axis}|{sid}|{i}|{theta}"
                    y = apply_degradation(
                        axis, torch.from_numpy(x.copy()), theta, SEED, geometry=geom, **kw
                    )
                    out[f"y|{key}"] = y.numpy()
                    name, value = draws(axis, shape, theta, kw)
                    if name:
                        out[f"d|{key}|{name}"] = value.astype(np.float32)
                    names.append(key)
                    print(key, float(np.abs(out[f"y|{key}"] - x).max()))
    out["cases"] = np.array(names)
    out["options"] = np.array(repr(CASES))
    np.savez_compressed(HERE / "degrade_volume_kspace_golden.npz", **out)


if __name__ == "__main__":
    main()
