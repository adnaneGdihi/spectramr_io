"""Time the native degrade ops and the coil mix against their Python owners on CPU.

One ``(1, 16, 320, 320)`` complex64 batch at θ = 0.6 through ``degrade_into`` (native draws) and
the owner's bound kernel (``sim2rank_sources``), then ``coil_mix_into`` against ``whiten_coils``,
at the thread counts given. torch runs on as many threads as the native call. ``--ops`` picks a
subset; ``--layout 16x1`` times the same elements as ``(16, 1, 320, 320)``.
"""

import argparse
import os

import numpy as np
import torch
from _harness import Recorder, bench, load_native, resolve_device
from spectramr.data.transforms.sim2rank_sources import SOURCES
from spectramr.infrastructure.physics.coil_basis import whiten_coils
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)

REGISTRY, THETA, SEED = "physics_registry", 0.6, 7
OPS = {
    "gibbs": {},
    "recon_apodization": {},
    "coil_miscal": {},
    "bias": {},
    "iq_ghost": {},
    "emi": {},
    "emi_burst": {},
    "coil_dropout": {"mode": "partial"},
    "spike": {},
    "correlated_coil_noise": {"n_coils": 16},
    "rigid_motion": {},
    "b0_geometric_distortion": {},
    "respiratory_motion": {},
    "local_intermittent_motion": {},
    "slice_pve": {},
    "tse_t2_blur": {},
    "t1_shot_blur": {},
    "flow_voids": {},
    "gradient_nonlinearity": {},
    "gradwarp_residual": {},
    "gradient_scaling_drift": {},
    "imperfect_inversion": {"ti_ms": 600.0},
    "imperfect_fat_sat": {},
    "sar_limited_flip": {},
    "field_contrast": {},
    "cs_recon_artifacts": {},
}
#: Ops whose native call takes the geometry's ``voxel_mm`` input (``None``: unknown, as ``geom``).
VOXEL = {
    "respiratory_motion",
    "local_intermittent_motion",
    "flow_voids",
    "gradwarp_residual",
    "gradient_scaling_drift",
    "imperfect_inversion",
    "imperfect_fat_sat",
    "sar_limited_flip",
}
#: Subject maps an op reads: (the owner's ``input_keys``, its ``inputs``, the native ``inputs``).
QMAP = np.random.default_rng(1).uniform(200.0, 2000.0, (1, 1, 320, 320)).astype(np.float32)
SUBJECT = {
    "imperfect_inversion": (
        {"qmaps": {"t1": "t1", "pd": "pd"}},
        {"qmaps": {"t1": torch.from_numpy(QMAP), "pd": torch.from_numpy(QMAP / 2000.0)}},
        {"qmaps.t1": QMAP, "qmaps.pd": QMAP / 2000.0},
    ),
    "field_contrast": (
        {"qmaps": {"t1": "t1", "t2": "t2"}},
        {"qmaps": {"t1": torch.from_numpy(QMAP), "t2": torch.from_numpy(QMAP / 10.0)}},
        {"qmaps.t1": QMAP, "qmaps.t2": QMAP / 10.0},
    ),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", help="cpu only: the native kernels are CPU code")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    p.add_argument("--ops", nargs="*", default=[*OPS, "whiten"])
    p.add_argument("--layout", choices=["1x16", "16x1"], default="1x16")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    args = p.parse_args()
    nat = load_native()
    if nat is None:
        raise SystemExit(1)
    device = resolve_device(args.device)
    rec = Recorder("degrade_ops", device)
    shape = (1, 16, 320, 320) if args.layout == "1x16" else (16, 1, 320, 320)
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    w = (rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16))).astype(np.complex64)
    geom = AcquisitionGeometry(mode=AcquisitionMode.SLICE_2D, voxel_mm=None)
    out, xt = np.empty_like(x), torch.from_numpy(x)
    kw = {"on_cuda": False, "warmup": args.warmup, "reps": args.reps}
    for t in args.threads:
        torch.set_num_threads(t)
        os.environ["RAYON_NUM_THREADS"] = str(t)
        params = f"{args.layout} t={t}"
        for name in args.ops:
            if name == "whiten":
                if shape[1] != 16:
                    continue
                wt = torch.from_numpy(w)
                rec.add("whiten/owner", params, bench(lambda: whiten_coils(xt, wt), **kw))
                rec.add(
                    "whiten/native",
                    params,
                    bench(lambda: nat.coil_mix_into(w, x, out, threads=t), **kw),
                )
                continue
            opts = OPS[name]
            if name == "correlated_coil_noise" and shape[1] != 16:
                opts = {}
            keys, given, native_given = SUBJECT.get(name, ({}, {}, {}))
            bound = SOURCES[REGISTRY].bind(name, dict(opts), keys)
            with torch.no_grad():
                owner = bench(lambda: bound.run(xt, THETA, SEED, geometry=geom, inputs=given), **kw)
            rec.add(f"{name}/owner", params, owner)
            inputs = ({"voxel_mm": None} if name in VOXEL else {}) | native_given or None
            native = bench(
                lambda: nat.degrade_into(
                    REGISTRY,
                    name,
                    x,
                    out,
                    THETA,
                    SEED,
                    options=opts or None,
                    threads=t,
                    inputs=inputs,
                ),
                **kw,
            )
            rec.add(f"{name}/native", params, native)


if __name__ == "__main__":
    main()
