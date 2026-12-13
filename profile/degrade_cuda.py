"""Time the CUDA degrade stage against the host path and the Python owner on CUDA.

Per op, on ``(B, 16, 320, 320)`` complex64 at θ = 0.6: the device stage (``spectramr_io.gpu``,
CUDA events around each call, warm, median), the host ``degrade_into`` at ``--threads`` (B = 1
and 8 only: the host 1-thread rigid motion is ~0.2 s an item) and the owner's bound kernel on
the same CUDA tensors (``sim2rank_sources``, when the plane tree is importable). The device
result is checked against the host at B = 1 (max |diff| / max |host|). GB/s is the call's
minimal traffic, ``x`` read once and ``out`` written once, against a device-to-device copy roof
of the same bytes measured here.
"""

import argparse
import os

import numpy as np
import torch
from _harness import Recorder, bench, load_native, resolve_device

REG, THETA, SEED = "physics_registry", 0.6, 7
OPS = {
    "rigid_motion": {},
    "correlated_coil_noise": {"n_coils": 16},
    "gibbs": {},
    "recon_apodization": {},
    "zero_fill_interp": {},
    "t2star_blur": {},
    "slice_pve": {},
    "offres_blur_noncartesian": {},
    "cs_recon_artifacts": {},
    "spike": {},
    "adc_clipping": {},
    "adc_quantization": {},
    "iq_ghost": {},
    "coil_dropout": {},
    "antialias_rolloff": {},
    "resolution_snr": {},
    "pulsatile_motion": {},
    "radial_undersamp": {},
    "emi_burst": {},
    "fov_foldover": {},
    "cartesian_undersamp": {},
    "complex_gaussian": {},
    "nyquist_ghost": {},
    "gfactor_noise": {},
    "pi_residual_aliasing": {},
    "random_motion": {},
}
# The SENSE axes read the voxel size from their inputs; the owner takes it from the geometry.
VOXEL = [1.0, 1.0, 1.0]
INPUTS = {"gfactor_noise": {"voxel_mm": VOXEL}, "pi_residual_aliasing": {"voxel_mm": VOXEL}}


def owner_runner(name: str, opts: dict):
    try:
        from spectramr.data.transforms.sim2rank_sources import SOURCES
        from spectramr.infrastructure.physics.degradations.geometry import (
            AcquisitionGeometry,
            AcquisitionMode,
        )
    except ImportError as exc:
        print(f"[owner] not importable ({exc}); owner rows skipped")
        return None
    voxel = tuple(VOXEL) if name in INPUTS else None
    geom = AcquisitionGeometry(mode=AcquisitionMode.SLICE_2D, voxel_mm=voxel)
    bound = SOURCES[REG].bind(name, dict(opts), {})
    return lambda xt: bound.run(xt, THETA, SEED, geometry=geom, inputs={})


def main() -> None:
    import spectramr.core.native_extension  # noqa: F401  (sets the quantile rank rule cs reads)

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    p.add_argument("--ops", nargs="*", default=list(OPS))
    p.add_argument("--coils", type=int, default=16)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--host-reps", type=int, default=5)
    p.add_argument("--no-owner", action="store_true")
    p.add_argument("--host-max-batch", type=int, default=8, help="host rows only up to this B")
    args = p.parse_args()
    nat = load_native()
    if nat is None:
        raise SystemExit(1)
    from spectramr_io import gpu

    device = resolve_device(args.device)
    if device.type != "cuda":
        raise SystemExit("the device stage runs on CUDA only")
    gpu.init()
    rec = Recorder("degrade_cuda", device)
    print(f"gpu {torch.cuda.get_device_name(device)}")
    c, n = args.coils, args.size
    for b in args.batches:
        rng = np.random.default_rng(b)
        x = rng.standard_normal((b, c, n, n)) + 1j * rng.standard_normal((b, c, n, n))
        x = x.astype(np.complex64)
        xt = torch.from_numpy(x).to(device)
        out = torch.empty_like(xt)
        nbytes = 2 * x.nbytes
        roof = bench(lambda: out.copy_(xt), on_cuda=True, warmup=5, reps=args.reps)
        rec.add("memcpy_d2d/roof", f"B={b}", roof | {"GBps": nbytes / roof["median_ms"] / 1e6})
        for name in args.ops:
            opts = OPS[name] if c == 16 else {}
            inputs = INPUTS.get(name)
            params = f"B={b} {c}x{n}x{n}"
            fn = lambda: gpu.degrade(  # noqa: E731
                REG, name, xt, THETA, SEED, options=opts, inputs=inputs, out=out
            )
            st = bench(fn, on_cuda=True, warmup=5, reps=args.reps, items=b, bytes_moved=nbytes)
            rec.add(f"{name}/cuda", params, st)
            if b <= args.host_max_batch:
                host_out = np.empty_like(x)
                for t in args.threads:
                    os.environ["RAYON_NUM_THREADS"] = str(t)
                    hf = lambda: nat.degrade_into(  # noqa: E731
                        REG, name, x, host_out, THETA, SEED, options=opts or None,
                        inputs=inputs, threads=t,
                    )
                    hs = bench(hf, on_cuda=False, warmup=1, reps=args.host_reps, items=b)
                    rec.add(f"{name}/host t={t}", params, hs)
                fn()
                got = out.cpu().numpy()
                err = float(np.abs(got - host_out).max() / np.abs(host_out).max())
                print(f"  parity {name} B={b}: max|cuda-host|/max|host| = {err:.3e}")
            if not args.no_owner:
                run = owner_runner(name, opts)
                if run is not None:
                    try:
                        with torch.no_grad():
                            st = bench(lambda: run(xt), on_cuda=True, warmup=2, reps=10, items=b)
                        rec.add(f"{name}/owner_cuda", params, st)
                    except Exception as exc:  # report and continue: the owner is a reference row
                        print(f"  owner {name} B={b} failed: {type(exc).__name__}: {exc}"[:160])


if __name__ == "__main__":
    main()
