"""Time the device physics-field degradations against the host path and the owner on CUDA.

Per op, on ``(B, C, N, N)`` complex64 at θ = 0.6: the device stage (``spectramr_io.gpu``, CUDA
events, warm, median), the host ``degrade_into`` at ``--threads`` (B <= ``--host-max-batch``)
and the owner's bound kernel on the same CUDA tensors when the plane tree is importable. Parity
against the host is printed at every host batch (max |diff| / max |host|).
"""

import argparse
import os

import numpy as np
import torch
from _harness import Recorder, bench, load_native, resolve_device

REG, THETA, SEED = "physics_registry", 0.6, 7


def _plane(n, seed, lo, hi, lead=(1, 1)):
    return np.random.default_rng(seed).uniform(lo, hi, lead + (n, n)).astype(np.float32)


def _qmaps(n):
    t1 = _plane(n, 5, 200.0, 2000.0)
    return {"qmaps.t1": t1, "qmaps.t2": t1 / 10.0, "qmaps.pd": t1 / 2000.0}


# op -> (options, inputs(n))
OPS = {
    "coil_miscal": ({}, lambda n: {}),
    "chemical_shift_phase": ({}, lambda n: {}),
    "b1_transmit": ({}, lambda n: {}),
    "dielectric_b1": ({}, lambda n: {}),
    "metal_artifact": ({}, lambda n: {}),
    "magic_angle": ({}, lambda n: {}),
    "field_contrast": ({}, _qmaps),
    "imperfect_inversion": ({"ti_ms": 700.0}, _qmaps),
    "imperfect_fat_sat": ({}, lambda n: {}),
    "rician": ({}, lambda n: {}),
    "b0": ({}, lambda n: {}),
    "susceptibility": ({}, lambda n: {}),
    "b0_drift": ({}, lambda n: {"voxel_mm": [3.0, 1.0, 1.0]}),
    "eddy": ({}, lambda n: {}),
    "concomitant_phase": ({}, lambda n: {}),
    "b0_geometric_distortion": ({}, lambda n: {}),
    "bias": ({}, lambda n: {}),
    "sar_limited_flip": ({}, lambda n: {}),
    "chemical_shift": ({}, lambda n: {}),
    "geometric_warp": ({}, lambda n: {}),
    "gradient_nonlinearity": ({}, lambda n: {}),
    "flow_ghosts": ({}, lambda n: {}),
    "flow_voids": ({}, lambda n: {}),
    "gradwarp_residual": ({}, lambda n: {}),
    "gradient_scaling_drift": ({}, lambda n: {}),
}


# The ops whose table row reads voxel_mm (stated as None for unit voxels).
VOX_OPS = {
    "metal_artifact", "flow_voids", "b0_drift", "gradient_scaling_drift", "b1_transmit",
    "dielectric_b1", "imperfect_fat_sat", "imperfect_inversion", "sar_limited_flip",
    "gradwarp_residual",
}


def owner_runner(name, opts, inputs, device, source=REG):
    try:
        from spectramr.data.transforms.sim2rank_sources import SOURCES
        from spectramr.infrastructure.physics.degradations.geometry import (
            AcquisitionGeometry,
            AcquisitionMode,
        )
    except ImportError as exc:
        print(f"[owner] not importable ({exc}); owner rows skipped")
        return None
    vox = inputs.get("voxel_mm")
    geom = AcquisitionGeometry(mode=AcquisitionMode.SLICE_2D, voxel_mm=vox and tuple(vox))
    keys, given = {}, {}
    for k, v in inputs.items():
        if k == "voxel_mm":
            continue
        head, _, tail = k.partition(".")
        t = torch.from_numpy(v).to(device)
        if tail:
            keys.setdefault(head, {})[tail] = tail
            given.setdefault(head, {})[tail] = t
        else:
            keys[k], given[k] = k, t
    bound = SOURCES[source].bind(name, dict(opts), keys)
    return lambda xt: bound.run(xt, THETA, SEED, geometry=geom, inputs=given)


def main() -> None:
    import spectramr.core.native_extension  # noqa: F401  (the quantile rank rule)

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    p.add_argument("--ops", nargs="*", default=list(OPS))
    p.add_argument("--coils", type=int, default=16)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--host-reps", type=int, default=3)
    p.add_argument("--no-owner", action="store_true")
    p.add_argument("--host-max-batch", type=int, default=8)
    p.add_argument("--source", default=REG, help="e.g. core_library (ops outside OPS: no options)")
    p.add_argument("--pool", default=None, help="call|sample, for the core ops that pool (contrast)")
    args = p.parse_args()
    nat = load_native()
    if nat is None:
        raise SystemExit(1)
    from spectramr_io import gpu

    device = resolve_device(args.device)
    if device.type != "cuda":
        raise SystemExit("the device stage runs on CUDA only")
    gpu.init()
    rec = Recorder("degrade_cuda_phys", device)
    print(f"gpu {torch.cuda.get_device_name(device)}")
    c, n = args.coils, args.size
    for b in args.batches:
        rng = np.random.default_rng(b)
        x = rng.standard_normal((b, c, n, n)) + 1j * rng.standard_normal((b, c, n, n))
        x = x.astype(np.complex64)
        xt = torch.from_numpy(x).to(device)
        out = torch.empty_like(xt)
        nbytes = 2 * x.nbytes
        for name in args.ops:
            opts, mk = OPS.get(name, ({}, lambda n: {}))
            inputs = ({"voxel_mm": None} if name in VOX_OPS else {}) | mk(n)
            params = f"B={b} {c}x{n}x{n}"
            try:
                fn = lambda: gpu.degrade(  # noqa: E731
                    args.source, name, xt, THETA, SEED, options=opts, inputs=inputs, out=out,
                    pool=args.pool,
                )
                st = bench(fn, on_cuda=True, warmup=5, reps=args.reps, items=b, bytes_moved=nbytes)
                rec.add(f"{name}/cuda", params, st)
            except Exception as exc:
                print(f"  cuda {name} B={b} failed: {type(exc).__name__}: {exc}"[:200])
                continue
            if b <= args.host_max_batch:
                host_out = np.empty_like(x)
                for t in args.threads:
                    os.environ["RAYON_NUM_THREADS"] = str(t)
                    hf = lambda: nat.degrade_into(  # noqa: E731
                        args.source, name, x, host_out, THETA, SEED, options=opts or None,
                        inputs=inputs, threads=t, pool=args.pool,
                    )
                    hs = bench(hf, on_cuda=False, warmup=1, reps=args.host_reps, items=b)
                    rec.add(f"{name}/host t={t}", params, hs)
                fn()
                got = out.cpu().numpy()
                err = float(np.abs(got - host_out).max() / np.abs(host_out).max())
                print(f"  parity {name} B={b}: max|cuda-host|/max|host| = {err:.3e}")
            if not args.no_owner:
                try:
                    run = owner_runner(name, opts, inputs, device, args.source)
                    if run is not None:
                        with torch.no_grad():
                            st = bench(lambda: run(xt), on_cuda=True, warmup=2, reps=10, items=b)
                        rec.add(f"{name}/owner_cuda", params, st)
                except Exception as exc:  # a reference row: report and continue
                    print(f"  owner {name} B={b} failed: {type(exc).__name__}: {exc}"[:200])


if __name__ == "__main__":
    main()
