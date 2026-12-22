"""Write ``degrade_retired_golden.npz``: the torch owners' outputs for the live parity cases of
``test_degrade_sense.py`` and ``test_degrade_catalogue3.py``.

Needs a spectraMR tree that still holds the torch kernels (gan_mri 8790d7b5bb; later ones call
this crate). Run from the repository root:
``PYTHONPATH=<spectraMR>/src:tests python tests/goldens/gen_degrade_retired_golden.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import spectramr_io
import test_degrade_catalogue3 as cat3
import test_degrade_sense as sense
import torch
from spectramr.data.transforms.sim2rank_sources import SOURCES
from spectramr.infrastructure.physics.degradations._common import _generator, derive_axis_seed
from spectramr.infrastructure.physics.degradations.catalogue import transmit_sar
from spectramr.infrastructure.physics.degradations.catalogue.recon_sense import (
    gfactor_noise_2d,
    pi_residual_2d,
)
from spectramr.infrastructure.physics.degradations.catalogue.sense_core import seeded_smooth_csm
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.per_sample_rng import per_sample_normal_pair, per_sample_rand

CPU = torch.device("cpu")
GEOM = AcquisitionGeometry(mode=AcquisitionMode.SLICE_2D, voxel_mm=None)


def _no_native(*_a, **_k):
    raise RuntimeError("an owner routed to spectramr_io cannot be a reference")


def maps(c, h, w, seed=3):
    csm = seeded_smooth_csm(1, c, (1, h, w), None, generator=_generator(CPU, seed), device=CPU)
    return csm[:, :, 0].numpy()


def draws_for(axis, x, given_maps):
    b, c, h, w = x.shape
    d = {}
    if not given_maps:
        gen = _generator(CPU, derive_axis_seed(sense.SEED, "csm"))
        d["csm"] = per_sample_rand(b, c, 8, generator=gen, device=CPU).numpy()
    if axis == "gfactor_noise":
        gen = _generator(CPU, derive_axis_seed(sense.SEED, "noise"))
        re, im = per_sample_normal_pair(b, c, 1, h, w, generator=gen, device=CPU)
        d["re"], d["im"] = re.numpy(), im.numpy()
    else:
        gen = _generator(CPU, derive_axis_seed(sense.SEED, "eps"))
        d["eps"] = per_sample_rand(b * c, 4, 4, generator=gen, device=CPU).numpy()
    return d


def sense_refs(out):
    fns = {"gfactor_noise": gfactor_noise_2d, "pi_residual_aliasing": pi_residual_2d}
    for name, case in sense.CASES.items():
        _, c, h, w = case["shape"]
        x = sense.image(*case["shape"])
        given = maps(c, h, w) if case.get("maps") else None
        if given is not None:
            out[f"maps__{name}"] = given
        for axis, fn in fns.items():
            opts, inputs = sense.kwargs_of(case, axis, c, given)
            kw = {}
            if "acceleration" in opts:
                kw["acceleration"] = tuple(float(v) for v in opts["acceleration"])
            if "n_coils" in opts:
                kw["n_coils"] = opts["n_coils"]
            if "voxel_mm" in inputs:
                kw["voxel_mm"] = tuple(inputs["voxel_mm"])
            if "coil_covariance" in inputs:
                kw["coil_covariance"] = inputs["coil_covariance"]
            if given is not None:
                kw["coil_maps"] = torch.from_numpy(given)
            for k, v in draws_for(axis, x, given is not None).items():
                out[f"draw__{axis}__{name}__{k}"] = v
            for theta in sense.THETAS:
                y = fn(torch.from_numpy(x), theta, sense.SEED, **kw)
                out[f"out__{axis}__{name}__{theta}"] = y.numpy()


def bound_run(axis, x, theta, opts, inputs=None, keys=None):
    bound = SOURCES["physics_registry"].bind(axis, dict(opts), keys or {})
    given = {k: torch.from_numpy(v) for k, v in (inputs or {}).items()}
    return bound.run(torch.from_numpy(x), theta, cat3.MASTER, geometry=GEOM, inputs=given).numpy()


def catalogue3_refs(out):
    for name, (theta, opts) in cat3.SAR_CASES.items():
        out[f"sar__{name}"] = bound_run("sar_limited_flip", cat3.X, theta, opts)
    etl, theta = cat3.ECHO_ETL, cat3.ECHO_THETA
    w = transmit_sar.echo_weights(
        180.0 - transmit_sar.MAX_REDUCTION_DEG * theta, etl, 10.0, 1000.0, 80.0
    ).numpy()
    echo = transmit_sar._echo_of_line(cat3.X.shape[2], etl, etl // 2).numpy()[0]
    out["sar__line_weights"] = w[echo]
    for bad in cat3.NON_FINITE:
        for part in ("re", "im"):
            x = cat3.cs_poisoned(bad, part)
            out[f"cs__{bad}__{part}"] = bound_run("cs_recon_artifacts", x, 0.6, {})
        for dtype in ("complex", "real"):
            x, fat = cat3.fat_poisoned(bad, dtype)
            out[f"csp__{bad}__{dtype}"] = bound_run(
                "chemical_shift_phase", x, 0.6, {}, {"fat_map": fat}, {"fat_map": "fat"}
            )


if __name__ == "__main__":
    for entry in ("degrade_into", "degrade_volume_into"):
        setattr(spectramr_io, entry, _no_native)
    refs: dict[str, np.ndarray] = {}
    sense_refs(refs)
    catalogue3_refs(refs)
    target = Path(__file__).with_name("degrade_retired_golden.npz")
    np.savez_compressed(target, **refs)
    print(f"{target}: {len(refs)} arrays")
