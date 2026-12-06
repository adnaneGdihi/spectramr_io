"""Write the second catalogue goldens (session 8) for ``test_degrade_catalogue.py``.

Run from the repository root, naming the files to write (never the earlier generators, whose
goldens must not move): ``PYTHONPATH=src python native/tests/goldens/gen_degrade_catalogue2_golden.py
sequence``. Same protocol and keys as ``gen_degrade_kspace_golden.write``.
"""

from __future__ import annotations

import json
import sys

import gen_degrade_kspace_golden as kspace
import numpy as np
import torch
from spectramr.infrastructure.physics.degradations.blocks import volume_fields
from spectramr.infrastructure.physics.degradations.catalogue import flow_vessels, hardware_gradient
from spectramr.infrastructure.physics.degradations.volume import geometric as volume_geometric

ALL = ("complex", "real", "nonfinite", "nonfinite_real")
TWO = ("complex", "real")
R = "physics_registry"
#: Family vii's line filters and D13's readout window (``degrade_catalogue_sequence_golden.npz``).
SEQUENCE = (
    (R, "slice_pve", "default", {}, None, None, (), ALL),
    (R, "slice_pve", "k8", {"max_kernel_px": 8}, None, None, (), TWO),
    (R, "tse_t2_blur", "default", {}, None, None, (), ALL),
    (R, "tse_t2_blur", "centric", {"order": "centric", "etl": 5, "esp_ms": 7.5}, None, None, (),
     TWO),
    (R, "tse_t2_blur", "long", {"etl": 40, "max_train_over_t2": 3.0}, None, None, (), ("complex",)),
    (R, "t1_shot_blur", "default", {}, None, None, (), ALL),
    (R, "t1_shot_blur", "centric", {"order": "centric", "ti_ms": 300.0, "fa_deg": 12.0}, None,
     None, (), TWO),
    (R, "t1_shot_blur", "fast", {"t1_ms": 400.0, "tr_ro_ms": 3.0, "max_train_over_t1": 2.0,
     "profile_ti_fa_ignored": "tse"}, None, None, (), ("complex",)),
)  # fmt: skip

#: D38 (``degrade_catalogue_flow2_golden.npz``): discs, a thickness, a vessel map, a short TE.
FLOW = (
    (R, "flow_voids", "default", {}, flow_vessels, "per_sample_rand", ("rand",), ALL),
    (R, "flow_voids", "thin", {"te_ms": 40.0}, flow_vessels, "per_sample_rand", ("rand",), TWO),
    (R, "flow_voids", "vmap", {"max_velocity_cm_s": 20.0}, flow_vessels, "per_sample_rand",
     ("rand",), ALL),
)  # fmt: skip
FLOW_SHAPE = (2, 3, 16, 12)
FLOW_VOXEL = {("flow_voids", "default"): None, ("flow_voids", "thin"): (2.5, 1.0, 1.0)}


def flow_inputs() -> dict:
    rng = np.random.default_rng(8)
    b, c, h, w = FLOW_SHAPE
    return {
        ("flow_voids", "vmap"): {
            "vessel_map": rng.uniform(-0.2, 1.2, (b, c, h, w)).astype(np.float32)
        }
    }


#: Family vi's warps (``degrade_catalogue_warp2_golden.npz``).
VG, PSR = volume_geometric, "per_sample_randn"
WARP = (
    (R, "gradient_nonlinearity", "default", {}, torch, "randn", ("randn",), ALL),
    (R, "gradient_nonlinearity", "sev", {"severity": 2e-4}, torch, "randn", ("randn",), TWO),
    (R, "gradwarp_residual", "default", {}, VG, PSR, ("randn",), ALL),
    (R, "gradwarp_residual", "vox", {"eps_max": 1.0}, VG, PSR, ("randn",), TWO),
    (R, "gradient_scaling_drift", "default", {}, hardware_gradient, "per_sample_rand", ("rand",),
     ALL),
    (R, "gradient_scaling_drift", "static", {"static_fraction": 1.0, "max_scale": 0.05},
     hardware_gradient, "per_sample_rand", ("rand",), TWO),
    (R, "gradient_scaling_drift", "n3", {"n_states": 3, "static_fraction": 0.2},
     hardware_gradient, "per_sample_rand", ("rand",), ("complex",)),
)  # fmt: skip
WARP_VOXEL = {
    ("gradwarp_residual", "default"): None,
    ("gradwarp_residual", "vox"): (3.0, 0.9, 1.2),
    ("gradient_scaling_drift", "default"): None,
}

#: D53 (``degrade_catalogue_fatsat_golden.npz``): the owner's two smooth fields, then given maps.
VF, PR, NAMES = volume_fields, "per_sample_rand", ("rand", "fat")
FATSAT = (
    (R, "imperfect_fat_sat", "default", {}, VF, PR, NAMES, ALL),
    (R, "imperfect_fat_sat", "band", {"band_hz": 40.0, "fat_fraction": 0.6}, VF, PR, NAMES, TWO),
    (R, "imperfect_fat_sat", "maps", {"max_db0_hz": 500.0}, VF, PR, NAMES, TWO),
)
FATSAT_SHAPE = (2, 2, 14, 11)
FATSAT_VOXEL = {("imperfect_fat_sat", "default"): None}


def fatsat_inputs() -> dict:
    rng = np.random.default_rng(10)
    b, _, h, w = FATSAT_SHAPE
    return {
        ("imperfect_fat_sat", "maps"): {
            "fat_map": rng.uniform(0.0, 2.0, (b, 1, h, w)).astype(np.float32),
            "b0_map_hz": rng.uniform(-150.0, 150.0, (h, w)).astype(np.float32),
        }
    }


FILES = {
    "sequence": ("degrade_catalogue_sequence_golden.npz", SEQUENCE, (2, 2, 13, 10), None, None),
    "warp": ("degrade_catalogue_warp2_golden.npz", WARP, (2, 2, 16, 12), None, WARP_VOXEL),
    "fatsat": (
        "degrade_catalogue_fatsat_golden.npz",
        FATSAT,
        FATSAT_SHAPE,
        fatsat_inputs,
        FATSAT_VOXEL,
    ),
    "flow": ("degrade_catalogue_flow2_golden.npz", FLOW, FLOW_SHAPE, flow_inputs, FLOW_VOXEL),
}


#: D54 (``degrade_catalogue_prep_golden.npz``): qmaps given per sample, and broadcast from 2-D.
PREP = (
    ("default", {"ti_ms": 600.0}, (2, 1, 14, 11), ALL),
    ("flat", {"ti_ms": 900.0, "max_inefficiency": 0.5}, (14, 11), TWO),
)
PREP_SHAPE = (2, 2, 14, 11)


def write_prep(file: str) -> None:
    """``kspace.write``'s keys for an op the binder binds only with ``input_keys`` (``qmaps``)."""
    xs = kspace.inputs(PREP_SHAPE)
    arrays = {"meta__torch": np.array(torch.__version__), "meta__master": np.array(kspace.MASTER)}
    arrays.update({f"x__{k}": v.numpy() for k, v in xs.items()})
    rng = np.random.default_rng(9)
    geom = kspace.AcquisitionGeometry(mode=kspace.AcquisitionMode.SLICE_2D, voxel_mm=None)
    axis = "imperfect_inversion"
    for variant, kwargs, mshape, kinds in PREP:
        q = {
            "t1": rng.uniform(200.0, 2000.0, mshape).astype(np.float32),
            "pd": rng.uniform(0.0, 3.0, mshape).astype(np.float32),
        }
        arrays[f"opts__{axis}__{variant}"] = np.array(json.dumps(kwargs))
        arrays[f"voxel__{axis}__{variant}"] = np.array(json.dumps(None))
        arrays.update({f"input__{axis}__{variant}__qmaps.{k}": v for k, v in q.items()})
        bound = kspace.SOURCES[R].bind(axis, dict(kwargs), {"qmaps": {"t1": "t1", "pd": "pd"}})
        qt = {"qmaps": {k: torch.from_numpy(v) for k, v in q.items()}}
        for kind in kinds:
            for theta in kspace.THETAS:
                with torch.no_grad():
                    out = bound.run(
                        xs[kind].clone(), theta, kspace.MASTER, geometry=geom, inputs=qt
                    )
                arrays[f"out__{R}__{axis}__{variant}__{kind}__{theta}"] = out.numpy()
    path = kspace.HERE / file
    np.savez_compressed(path, **arrays)
    print(path, path.stat().st_size, "bytes", len(arrays), "arrays")


if __name__ == "__main__":
    if "prep" in sys.argv[1:]:
        write_prep("degrade_catalogue_prep_golden.npz")
    for name in [n for n in sys.argv[1:] if n != "prep"]:
        file, ops, shape, given, voxel = FILES[name]
        kspace.write(file, ops, shape, given() if given else None, voxel)
