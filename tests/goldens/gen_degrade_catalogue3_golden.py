"""Write the third catalogue goldens (session 9) for ``test_degrade_catalogue.py``.

Run from the repository root, naming the files to write (never the earlier generators, whose
goldens must not move): ``PYTHONPATH=src python native/tests/goldens/gen_degrade_catalogue3_golden.py
sar field``, ``offres``. Same protocol and keys as ``gen_degrade_kspace_golden.write``.
"""

from __future__ import annotations

import json
import sys

import gen_degrade_kspace_golden as kspace
import numpy as np
import torch
from spectramr.infrastructure.physics.degradations.blocks import volume_fields

ALL = ("complex", "real", "nonfinite", "nonfinite_real")
TWO = ("complex", "real")
R = "physics_registry"
#: D55 (``degrade_catalogue_sar_golden.npz``): the default train, a TE, a short odd train, a
#: train longer than the slice, and a single echo.
SAR = (
    (R, "sar_limited_flip", "default", {}, None, None, (), ALL),
    (R, "sar_limited_flip", "te", {"te_ms": 40.0, "t2_ms": 60.0, "max_reduction_deg": 90.0},
     None, None, (), TWO),
    (R, "sar_limited_flip", "odd", {"etl": 5, "esp_ms": 12.5, "t1_ms": 600.0}, None, None, (),
     TWO),
    (R, "sar_limited_flip", "long", {"etl": 24, "esp_ms": 6.0, "te_ms": 30.0}, None, None, (),
     ("complex",)),
    (R, "sar_limited_flip", "one", {"etl": 1}, None, None, (), ("complex",)),
)  # fmt: skip
SAR_VOXEL = {("sar_limited_flip", "default"): None}

#: D70 (``degrade_catalogue_field2_golden.npz``): maps per sample, per coil and flat to a batch of
#: one, a background of zero T1 / T2, and the spin-echo and GRE signals.
FIELD = (
    ("default", {}, (2, 1), ("complex", "real", "nonfinite")),
    ("coils", {"sequence": "spin_echo", "tr_ms": 2000.0, "te_ms": 80.0}, (1, 2), TWO),
    ("gre", {"fa_deg": 25.0, "tr_ms": 30.0, "te_ms": 5.0, "b0_T": 1.5, "beta": 0.3}, (1, 1), TWO),
)
FIELD_SHAPE = (2, 2, 14, 11)


def write_field(file: str) -> None:
    """``kspace.write``'s keys for an op the binder binds only with ``input_keys`` (``qmaps``)."""
    xs = kspace.inputs(FIELD_SHAPE)
    arrays = {"meta__torch": np.array(torch.__version__), "meta__master": np.array(kspace.MASTER)}
    arrays.update({f"x__{k}": v.numpy() for k, v in xs.items()})
    rng = np.random.default_rng(19)
    geom = kspace.AcquisitionGeometry(mode=kspace.AcquisitionMode.SLICE_2D, voxel_mm=None)
    axis, (_, _, h, w) = "field_contrast", FIELD_SHAPE
    for variant, kwargs, (mb, mc), kinds in FIELD:
        shape = (mb, mc, h, w)
        q = {
            "t1": rng.uniform(300.0, 2500.0, shape).astype(np.float32),
            "t2": rng.uniform(30.0, 250.0, shape).astype(np.float32),
            "pd": rng.uniform(0.2, 1.0, (mb, 1, h, w)).astype(np.float32),
        }
        q["t1"][..., :2, :] = 0.0  # background rows: ratio 1
        q["t2"][..., :, -1] = -1.0
        arrays[f"opts__{axis}__{variant}"] = np.array(json.dumps(kwargs))
        arrays.update({f"input__{axis}__{variant}__qmaps.{k}": v for k, v in q.items()})
        keys = {"qmaps": {k: k for k in q}}
        bound = kspace.SOURCES[R].bind(axis, dict(kwargs), keys)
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


#: D66 (``degrade_catalogue_cs_golden.npz``): the default (H padded 15 -> 16, W 10 -> 12), three
#: levels, no wavelet level (data consistency alone), and a zero threshold with flat weights.
CS = (
    (R, "cs_recon_artifacts", "default", {}, torch, "multinomial", ("lines",), TWO),
    (R, "cs_recon_artifacts", "levels",
     {"wavelet_levels": 3, "iterations": 4, "r_max": 3.0, "lambda_max": 0.05}, torch,
     "multinomial", ("lines",), ("complex",)),
    (R, "cs_recon_artifacts", "flat", {"wavelet_levels": 0, "iterations": 3}, torch,
     "multinomial", ("lines",), ("complex",)),
    (R, "cs_recon_artifacts", "nolam",
     {"lambda_max": 0.0, "alpha": 0.0, "center_fraction": 0.3}, torch, "multinomial", ("lines",),
     ("complex",)),
)  # fmt: skip
CS_SHAPE = (2, 2, 15, 10)


def cs_lines(file: str) -> None:
    """The owner draws positions in the ACS complement (``free[pick]``); record the lines."""
    path = kspace.HERE / file
    z = dict(np.load(path))
    for key in [k for k in z if k.startswith("draw__") and "cs_recon_artifacts" in k]:
        _, _, _, variant, _, theta, _ = key.split("__")
        opts = {"r_max": 6.0, "wavelet_levels": 2, "center_fraction": 0.08}
        opts |= json.loads(str(z[f"opts__cs_recon_artifacts__{variant}"]))
        step = 2 ** opts["wavelet_levels"]
        h = -(-CS_SHAPE[2] // step) * step
        r = 1.0 + (opts["r_max"] - 1.0) * float(theta)
        acs = min(max(1, int(opts["center_fraction"] * h)), max(1, round(h / r)))
        y0 = h // 2 - acs // 2
        free = np.array([y for y in range(h) if not y0 <= y < y0 + acs])
        z[key] = free[z[key].astype(np.int64)].astype(np.float32)
    np.savez_compressed(path, **z)


#: D59 (``degrade_catalogue_offres_golden.npz``): the default trajectory and readout, a shorter
#: readout with one cycle, and a given spoke count and length; the field's one ``per_sample_rand``.
OFFRES = (
    (R, "offres_blur_noncartesian", "default", {}, volume_fields, "per_sample_rand", ("rand",),
     TWO),
    (R, "offres_blur_noncartesian", "short", {"t_ro_ms": 2.5, "max_cycles": 1.0}, volume_fields,
     "per_sample_rand", ("rand",), ("complex",)),
    (R, "offres_blur_noncartesian", "spokes", {"n_spokes": 11, "samples_per_spoke": 20},
     volume_fields, "per_sample_rand", ("rand",), ("complex",)),
)  # fmt: skip

FILES = {
    "sar": ("degrade_catalogue_sar_golden.npz", SAR, (2, 2, 15, 10), None, SAR_VOXEL),
    "offres": ("degrade_catalogue_offres_golden.npz", OFFRES, (2, 2, 16, 13), None, None),
    "cs": ("degrade_catalogue_cs_golden.npz", CS, CS_SHAPE, None, None),
}

if __name__ == "__main__":
    if "field" in sys.argv[1:]:
        write_field("degrade_catalogue_field2_golden.npz")
    for name in [n for n in sys.argv[1:] if n != "field"]:
        file, ops, shape, given, voxel = FILES[name]
        kspace.write(file, ops, shape, given() if given else None, voxel)
        if name == "cs":
            cs_lines(file)
