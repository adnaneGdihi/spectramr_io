"""Write ``degrade_volume_chemistry_golden.npz`` for ``test_degrade_volume_chemistry.py`` from the
owner's torch path (``catalogue/{metal_chemistry,chemical_shift_phase,flow,hardware_field,
recon_gradwarp,sequence_offres}.py``) in both acquisition modes, with the owner's own draws
replayed from its seeded generator.

Run from the repository root with a spectraMR tree on ``PYTHONPATH``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.infrastructure.physics.degradations._common import (
    _generator,
    derive_axis_seed,
)
from spectramr.infrastructure.physics.degradations.catalogue.sequence_offres import (
    offres_blur_volume,
)
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
    LineOrder,
    SliceOrder,
)
from spectramr.infrastructure.physics.degradations.registry import apply_degradation
from spectramr.infrastructure.physics.per_sample_rng import per_sample_rand, per_sample_randn

HERE = Path(__file__).parent
SEED = 20261230
CPU = torch.device("cpu")
SHAPES = {"even": (2, 2, 4, 8, 6), "odd": (1, 2, 5, 7, 9), "one": (2, 1, 1, 9, 8)}
# theta 0.5 on complex input for these only, to hold the file's size.
KEPT = (("even", "ms"), ("odd", "vol"))
VOX = (3.0, 1.5, 1.2)
GEOMS = {
    "ms": {"mode": "multislice_2d", "voxel_mm": VOX, "slice_thickness_mm": 2.2},
    "ms_gap": {
        "mode": "multislice_2d",
        "voxel_mm": VOX,
        "slice_gap_mm": 0.5,
        "slice_order": "sequential",
        "b0_axis": "pe",
    },
    "ms_bare": {"mode": "multislice_2d"},
    "vol": {"mode": "volume_3d", "voxel_mm": VOX, "line_order": "centric"},
    "vol_ro": {"mode": "volume_3d", "voxel_mm": VOX, "line_order": "kz_inner", "b0_axis": "ro"},
    "vol_bare": {"mode": "volume_3d"},
}
# axis -> (options, inputs) variants; an input is a recipe of `tensor_input`.
CASES = {
    "metal_artifact": [({}, ()), ({"gradient_echo": True, "rf_bandwidth_hz": 500.0}, ())],
    "chemical_shift_phase": [({}, ()), ({"fat_fraction": 0.5}, ()), ({}, ("fat_map",))],
    "flow_ghosts": [({}, ()), ({"t_card_ms": 830.0}, ("vessel_map",))],
    "flow_voids": [({}, ()), ({"te_ms": 9.0}, ("vessel_map",))],
    "b0_drift": [({}, ()), ({"sequence": "epi", "esp_s": 0.0007}, ())],
    "gradient_delay": [({}, ())],
    "gradwarp_residual": [({}, ()), ({"eps_max": 3.0}, ())],
    "offres_blur_noncartesian": [
        ({}, ()),
        ({"t_ro_ms": 8.0, "n_spokes": 9, "samples_per_spoke": 12}, ("b0_map_hz",)),
        ({"samples_per_spoke": 10}, ("trajectory", "readout_times_s")),
    ],
}


def geometry(spec):
    kw = dict(spec)
    mode = AcquisitionMode(kw.pop("mode"))
    if "slice_order" in kw:
        kw["slice_order"] = SliceOrder(kw["slice_order"])
    if "line_order" in kw:
        kw["line_order"] = LineOrder(kw["line_order"])
    return AcquisitionGeometry(mode, kw.pop("voxel_mm", None), **kw)


def tensor_input(name, shape):
    b, c, d, h, w = shape
    rng = np.random.default_rng(sum(shape) + len(name))
    if name == "fat_map":
        return rng.uniform(0.0, 1.0, (1, 1, d, h, w)).astype(np.float32)
    if name == "vessel_map":
        return rng.uniform(-0.3, 1.3, (b, 1, d, 1, w)).astype(np.float32)
    if name == "b0_map_hz":
        return rng.normal(0.0, 80.0, (b, c, d, h, w)).astype(np.float32)
    angles = np.arange(8) * 2.39996
    k = np.linspace(-np.pi, np.pi, 10, endpoint=False)
    if name == "trajectory":
        traj = np.stack([np.outer(np.cos(angles), k), np.outer(np.sin(angles), k)])
        return traj.reshape(2, -1).astype(np.float32)
    return np.tile(k / (2 * np.pi) * 6e-3, 8).astype(np.float32)


def owner(axis, x, theta, spec, opts, given):
    """The owner's output. Its multislice off-resonance blur is the slice kernel on the folded
    slices, which spectraMR already runs in spectramr_io, so the torch kernel is called here."""
    if axis == "offres_blur_noncartesian" and spec["mode"] == "multislice_2d":
        b, c, d, h, w = x.shape
        fold = {
            k: v.reshape(b, c * d, 1, h, w) if k == "b0_map_hz" else v for k, v in given.items()
        }
        one = AcquisitionGeometry(AcquisitionMode.SLICE_2D, None)
        y = offres_blur_volume(x.reshape(b, c * d, 1, h, w), theta, SEED, one, **opts, **fold)
        return y.reshape(x.shape)
    return apply_degradation(axis, x, theta, SEED, geometry=geometry(spec), **opts, **given)


def draws(axis, shape, inputs):
    """The owner's draws of one call under the native draw names."""
    b = shape[0]
    g = _generator(CPU, SEED)
    if axis == "metal_artifact":
        z0 = per_sample_rand(b, 1, generator=_generator(CPU, SEED + 1))
        return {"rand": per_sample_rand(b, 3, generator=g), "z0": z0}
    if axis in ("flow_ghosts", "flow_voids"):
        return {"rand": per_sample_rand(b, 11, generator=g)}
    if axis == "gradwarp_residual":
        return {"randn": per_sample_randn(b, 3, 16, generator=g, device=CPU)}
    if axis == "offres_blur_noncartesian" and "b0_map_hz" not in inputs:
        g = _generator(CPU, derive_axis_seed(SEED, "offres_b0"))
    elif axis != "chemical_shift_phase" or "fat_map" in inputs:
        return {}
    return {"rand": torch.stack([torch.rand((4, 4), generator=g) for _ in range(b)])}


def image(shape, real):
    rng = np.random.default_rng(shape[-1] * 31 + shape[-2])
    z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    z[..., 2:5, 2:5] += 3.0
    return z.real.astype(np.float32) if real else z.astype(np.complex64)


def main() -> None:
    out = {"seed": np.int64(SEED), "spec": np.array(repr((SHAPES, GEOMS, CASES)))}
    names = []
    for sid, shape in SHAPES.items():
        for dtype in ("c", "r"):
            out[f"x|{sid}|{dtype}"] = image(shape, dtype == "r")
        for axis, variants in CASES.items():
            for i, (opts, inputs) in enumerate(variants):
                given = {k: tensor_input(k, shape) for k in inputs}
                for k, v in given.items():
                    out[f"in|{sid}|{k}"] = v
                for k, v in draws(axis, shape, inputs).items():
                    out[f"d|{axis}|{sid}|{i}|{k}"] = v.numpy().ravel().astype(np.float32)
                for gid, spec in GEOMS.items():
                    for dtype, theta in (("c", 1.0), ("c", 0.5), ("r", 0.5), ("r", 0.0)):
                        x = out[f"x|{sid}|{dtype}"]
                        if (dtype, theta) == ("c", 0.5) and (sid, gid) not in KEPT:
                            continue
                        tensors = {k: torch.from_numpy(v) for k, v in given.items()}
                        y = owner(
                            axis, torch.from_numpy(x.copy()), theta, spec, opts, tensors
                        ).numpy()
                        if np.iscomplexobj(y) and dtype == "r":
                            y = np.abs(y)  # spectramr_io's domain for a real input
                        key = f"{axis}|{sid}|{i}|{gid}|{dtype}|{theta}"
                        if theta == 0.0:  # the input itself, or its magnitude
                            signed = bool((y == x).all())
                            assert signed or (y == np.abs(x)).all(), key
                            out[f"y|{key}"] = np.array(signed)
                        else:
                            out[f"y|{key}"] = y
                        names.append(key)
        print(sid, len(names))
    out["cases"] = np.array(names)
    np.savez_compressed(HERE / "degrade_volume_chemistry_golden.npz", **out)


if __name__ == "__main__":
    main()
