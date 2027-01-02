"""Write ``degrade_volume_motion_golden.npz`` for ``test_degrade_volume_motion.py`` from the
owner's motion axes through ``apply_degradation(..., geometry=...)``. The draws are replayed from
the owner's generators and recorded beside each output; ``draws_of`` also serves the live sweep.

Run from the repository root with a spectraMR tree on ``PYTHONPATH``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.infrastructure.physics.degradations._common import _generator
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
    LineOrder,
    SliceOrder,
)
from spectramr.infrastructure.physics.degradations.registry import (
    apply_degradation,
    derive_axis_seed,
)
from spectramr.infrastructure.physics.per_sample_rng import per_sample_rand

HERE = Path(__file__).parent
SEED = 20270102
CPU = torch.device("cpu")

#: case: (axis, options)
CASES = {
    "translation_drift": ("translation_drift", {}),
    "sudden_motion": ("sudden_motion", {}),
    "random_motion": ("random_motion", {}),
    "rigid_motion": ("rigid_motion", {}),
    "rigid_shift_only": ("rigid_motion", {"max_rotation": 0.0, "max_translation": 2.5}),
    "pulsatile_motion": ("pulsatile_motion", {}),
    "respiratory_motion": ("respiratory_motion", {}),
    "respiratory_pe": (
        "respiratory_motion",
        {"si_axis": "pe", "ap_axis": "ro", "trace": "sinusoid", "reference": "exhale"},
    ),
    "respiratory_ro": ("respiratory_motion", {"si_axis": "ro", "ap_axis": "slice"}),
    "respiratory_shift": (
        "respiratory_motion",
        {"si_axis": "pe", "ap_axis": "ro", "peak_ap_scale": 0.0},
    ),
    "local_intermittent_motion": ("local_intermittent_motion", {"max_block_fraction": 0.8}),
    "gradient_scaling_drift": ("gradient_scaling_drift", {"max_scale": 0.1, "n_states": 4}),
    "gradient_scaling_static": ("gradient_scaling_drift", {"static_fraction": 1.0}),
    "mechanical_vibration": ("mechanical_vibration", {"frequency_hz": 23.0}),
}

#: The native geometry of each mode; the owner's is built from it.
GEOMS = {
    "ms": {"mode": "multislice_2d", "voxel_mm": [3.0, 1.0, 1.5]},
    "seq": {"mode": "multislice_2d", "slice_order": "sequential"},
    "vol": {"mode": "volume_3d", "voxel_mm": [2.0, 1.0, 1.5]},
    "centric": {"mode": "volume_3d", "line_order": "centric"},
}


def owner_geometry(g):
    return AcquisitionGeometry(
        AcquisitionMode(g["mode"]),
        g.get("voxel_mm") and tuple(g["voxel_mm"]),
        slice_order=SliceOrder(g.get("slice_order", "interleaved")),
        line_order=LineOrder(g.get("line_order", "linear")),
    )


def draws_of(axis, seed, shape, geom):
    """The owner's draws of one call, under the native names."""
    b, _, d, h, _ = shape
    interleaved = geom["mode"] == "multislice_2d" and "slice_order" not in geom

    def uniform(*size, seed=seed):
        return per_sample_rand(*size, generator=_generator(CPU, seed)).numpy().ravel()

    def call(seed=seed):
        return torch.rand(1, generator=_generator(CPU, seed), dtype=torch.float64).numpy()

    if axis == "random_motion":
        if interleaved:
            return {}  # the owner's slice axis draws from this library
        return {"rand": uniform(b, d, h)}
    if axis == "rigid_motion":
        shots = min(8, d * h)
        n = 2 if geom["mode"] == "multislice_2d" else 3
        return {"rand": uniform(b, n * shots + n * d * h)}
    if axis == "pulsatile_motion":
        return {"phase0": call() / (2 * np.pi)}  # the owner adds it in radians, native in cycles
    if axis == "respiratory_motion":
        return {"t0": call()}
    if axis == "local_intermittent_motion":
        region, block = (derive_axis_seed(seed, k) for k in ("region", "block"))
        return {"rand": uniform(b, 8, seed=region), "block": call(block)}
    if axis == "gradient_scaling_drift":
        return {"rand": uniform(b, 3)}
    if axis == "mechanical_vibration":
        return {"rand": uniform(b, 2)}
    return {}


def owner(axis, x, theta, seed, geom, options):
    y = apply_degradation(
        axis, torch.from_numpy(x), theta, seed, geometry=owner_geometry(geom), **options
    )
    return y.numpy()


def phantom(shape, seed=7):
    """Noise with a bright off-centre block, so a shift or a warp of it is visible."""
    rng = np.random.default_rng(seed)
    z = 0.3 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    h, w = shape[-2:]
    z[..., h // 4 : h // 2 + 2, w // 3 : 2 * w // 3] += 3.0
    return z.astype(np.complex64)


def main() -> None:
    shape = (2, 2, 4, 15, 12)
    x = phantom(shape)
    out = {"x": x, "seed": np.int64(SEED)}
    for case, (axis, options) in CASES.items():
        for mode, geom in GEOMS.items():
            y = owner(axis, x, 0.8, SEED, geom, options)
            out[f"{case}__{mode}"] = y
            for name, value in draws_of(axis, SEED, shape, geom).items():
                out[f"draw__{case}__{mode}__{name}"] = value
            print(case, mode, float(np.abs(y - x).max()))
    np.savez_compressed(HERE / "degrade_volume_motion_golden.npz", **out)


if __name__ == "__main__":
    main()
