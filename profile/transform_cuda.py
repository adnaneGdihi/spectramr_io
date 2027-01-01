"""Time the CUDA stage transforms against the host stage and the Python owner on CUDA.

Per stage, on ``(B, 1, 256, 256, 96)`` float32 (L4's census ``vol3d``; ``--shape`` for others):
the device (``spectramr_io.gpu.transform``, CUDA events around each call, warm, median), the host
stage through the plane at ``--threads`` (``RAYON_NUM_THREADS``, B = 1 only: the host runs items
one by one, so B items cost B times one), and the owner's torch ``add_artifact`` on the same CUDA
tensors where it has one. The device result is checked against the host at B = 1. GB/s is the
call's minimal traffic (x read once, out written once) against a device-to-device copy roof.
"""

import argparse
import os

import numpy as np
import torch
from _harness import Recorder, bench, load_native, resolve_device

ROOT = 13
COEF = [0.37 * float(np.sin(1.3 * i)) for i in range(20)]
OPS = {
    "RandomRicianNoise": {"noise_level": 0.05},
    "BiasField": {"coefficients": COEF, "order": 3, "invert": False},
    "Ghosting": {"num_ghosts": 6, "axis": 0, "intensity": 0.7, "restore": None},
    "Spike": {"spikes_positions": [[0.1, 0.2, 0.3], [0.6, 0.7, 0.4]], "intensity": 2.0,
              "invert": False},
    "RandomMotionBlur": {"motion_intensity": 0.8, "blur_kernel_size": 5},
    "RandomElasticDeformation": {},
    "SyntheticLesionTransform": {},
}  # fmt: skip
DRAWN = ("RandomRicianNoise", "RandomElasticDeformation")
_BLUR = {}


def blur_stage():
    """The one plane RandomMotionBlur instance (its key fixes the direction) and its stream key."""
    if not _BLUR:
        import spectramr_io as nat
        from spectramr.data.plane.project.intensity_augmentation import RandomMotionBlur

        o = OPS["RandomMotionBlur"]
        st = RandomMotionBlur(o["motion_intensity"], o["blur_kernel_size"])
        o["instance_key"] = st.instance_key
        tok = f"plane|run|RandomMotionBlur|direction|{st.instance_key}"
        _BLUR.update(stage=st, seed=nat.derive_seed(ROOT, "data_sample", [tok]))
    return _BLUR["stage"], _BLUR["seed"]


def plane_stage(name, o):
    from spectramr.data.plane.project.intensity_augmentation import RandomRicianNoise
    from spectramr_io.subjects.artifacts import Ghosting, Spike
    from spectramr_io.subjects.intensity import BiasField

    if name == "RandomMotionBlur":
        return blur_stage()[0]
    if name == "SyntheticLesionTransform":
        from spectramr.data.plane.project.synthetic_lesion import SyntheticLesionTransform

        st = SyntheticLesionTransform(n_lesions=3, keys=("input",), seed=7)
        o.update(st._plane_options())
        return st
    if name == "RandomElasticDeformation":
        from spectramr_io.subjects.elastic import RandomElasticDeformation

        st = RandomElasticDeformation(7, 7.5)
        o.update(st._plane_options())
        return st
    return {
        "Ghosting": lambda: Ghosting(o.get("num_ghosts"), o.get("axis"), o.get("intensity"),
                                     o.get("restore")),
        "Spike": lambda: Spike(o.get("spikes_positions"), o.get("intensity")),
        "BiasField": lambda: BiasField(o.get("coefficients"), o.get("order")),
        "RandomRicianNoise": lambda: RandomRicianNoise(o.get("noise_level")),
    }[name]()  # fmt: skip


def host_call(name, o, v):
    import spectramr.data.plane as T

    stage = plane_stage(name, o)

    def run():
        s = T.Subject(input=T.ScalarImage(tensor=v), file_id="p0", slice_index=0)
        with T.draw_scope("p0", pass_index=0, seed=ROOT):
            return stage(s)["input"].data

    return run


def owner_call(name, o):
    try:
        from spectramr.data.volumes.ghosting import Ghosting
        from spectramr.data.volumes.spike import Spike
    except ImportError as exc:
        print(f"[owner] not importable ({exc})")
        return None
    if name == "Ghosting":
        g = Ghosting(o["num_ghosts"], o["axis"], o["intensity"], o["restore"])
        return lambda t: g.add_artifact(t, o["num_ghosts"], o["axis"], o["intensity"], o["restore"])
    if name == "Spike":
        s = Spike(np.array(o["spikes_positions"]), o["intensity"])
        # The owner spikes one channel at a time (its apply loops over image.data).
        return lambda t: [s.add_artifact(c, np.array(o["spikes_positions"]), o["intensity"]) for c in t]
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    p.add_argument("--ops", nargs="*", default=list(OPS))
    p.add_argument("--shape", type=int, nargs=4, default=[1, 256, 256, 96])
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--host-reps", type=int, default=5)
    args = p.parse_args()
    nat = load_native()
    if nat is None:
        raise SystemExit(1)
    from spectramr_io import gpu

    device = resolve_device(args.device)
    gpu.init()
    rec = Recorder("transform_cuda", device)
    print(f"gpu {torch.cuda.get_device_name(device)}")
    c, nx, ny, nz = args.shape
    for b in args.batches:
        g = torch.Generator().manual_seed(b)
        v = torch.rand((b, c, nx, ny, nz), generator=g) + 0.05
        xt = v.to(device)
        out = torch.empty_like(xt)
        nbytes = 2 * v.numel() * 4
        roof = bench(lambda: out.copy_(xt), on_cuda=True, warmup=5, reps=args.reps)
        rec.add("memcpy_d2d/roof", f"B={b}", roof | {"GBps": nbytes / roof["median_ms"] / 1e6})
        for name in args.ops:
            o = OPS[name]
            if name in ("RandomElasticDeformation", "SyntheticLesionTransform") and not o:
                plane_stage(name, o)
            params = f"B={b} {c}x{nx}x{ny}x{nz}"
            seeds = [nat.plane_draw_seed(ROOT, 0, "p0", name, "0")] * b
            kw = {"seeds": seeds} if name in DRAWN else {}
            if name == "RandomMotionBlur":
                kw = {"seeds": [blur_stage()[1]] * b}
            fn = lambda: gpu.transform(name, xt, o, out=out, **kw)  # noqa: E731
            st = bench(fn, on_cuda=True, warmup=5, reps=args.reps, items=b, bytes_moved=nbytes)
            rec.add(f"{name}/cuda", params, st)
            if b == 1:
                for t in args.threads:
                    os.environ["RAYON_NUM_THREADS"] = str(t)
                    hf = host_call(name, o, v[0].clone())
                    hs = bench(hf, on_cuda=False, warmup=1, reps=args.host_reps, items=1)
                    rec.add(f"{name}/host t={t}", params, hs)
                ref = hf().numpy()
                fn()
                got = out[0].cpu().numpy()
                err = float(np.abs(got - ref).max() / np.abs(ref).max())
                print(f"  parity {name}: rel {err:.3e}, {(got != ref).sum()} voxels not bitwise")
            run = owner_call(name, o)
            if run is not None:
                try:
                    one = lambda: [run(xt[k]) for k in range(b)]  # noqa: E731
                    st = bench(one, on_cuda=True, warmup=2, reps=10, items=b)
                    rec.add(f"{name}/owner_cuda", params, st)
                except Exception as exc:  # a reference row: report and continue
                    print(f"  owner {name} B={b} failed: {type(exc).__name__}: {exc}"[:200])


if __name__ == "__main__":
    main()
