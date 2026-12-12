"""Time L9c's CUDA intensity stages against the host stage and torch's equivalent op on CUDA.

Per stage, on ``(B, 1, 256, 256, 96)`` float32 (``--shape`` for others): the device
(``spectramr_io.gpu.transform``, CUDA events, warm, median), the host stage through the plane at
``--threads`` (B = 1; the host runs items one by one), and the same arithmetic written as torch
ops on the device tensors (``torch/cuda``; the owner runs these stages on the host, so this row is
the "just use torch" baseline, not the owner's path). Parity against the host is printed at B = 1.
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from _harness import Recorder, bench, load_native, resolve_device

ROOT = 13
SEL = {"include": None, "exclude": None}
OPS = {
    "Noise": ({"mean": 0.1, "std": 0.3, "seed": 1234, "invert": False, **SEL}, None),
    "Gamma": ({"gamma": 0.7, "invert": False, **SEL}, None),
    "RandomBrightness": ({"brightness_range": (0.8, 1.2), **SEL}, "draw"),
    "RandomContrast": ({"contrast_range": (0.7, 1.3), **SEL}, "draw"),
    "ZNormalization": ({"masked": False, **SEL}, None),
    "RescaleIntensity": ({"percentiles": (0.5, 99.5), "out_min_max": (0, 1), "in_min_max": None,
                          "masked": False, **SEL}, None),
    "RescaleIntensity(0,100)": ({"percentiles": (0, 100), "out_min_max": (0, 1),
                                 "in_min_max": None, "masked": False, **SEL}, None),
    "Blur": ({"std": 1.5, **SEL}, None),
    "ImageNormalizationTransform": ({"strategy": "percentile", "eps": 1e-8, "out_range": (0.0, 1.0),
                                     "percentile": 0.99, "clamp": True, "min_scale": 1e-6,
                                     "source": "bench", "zero_std": "add_eps",
                                     "magnitude": "owner_layouts"}, None),
    "UnitRange": ({"keys": ["input"], "units": "normalized"}, None),
    "Flip": ({"axes": [0, 2], **SEL}, None),
    "Affine": (None, None),
    "Affine(otsu)": (None, None),
    "ZNormalization(stage)": ({"masked": False, **SEL}, None),
    "ZNormalization(masked)": ({"masked": True, **SEL}, None),
    "RescaleIntensity(masked)": ({"percentiles": (0.5, 99.5), "out_min_max": (0, 1),
                                  "in_min_max": None, "masked": True, **SEL}, None),
}
# Rows run through gpu_stage.stage (the Subject path); "(masked)" rows read MASK as input.mask.
STAGED = {"ZNormalization(stage)", "ZNormalization(masked)", "RescaleIntensity(masked)"}
AFFINE = dict(scales=(1.1, 0.9, 1.0), degrees=(5, -7, 12), translation=(2.5, -1.0, 0.5))


def options(name):
    o, draw = OPS[name]
    if o is None:
        from spectramr.data.plane.affine import Affine

        pad = {"default_pad_value": "otsu"} if name == "Affine(otsu)" else {}
        o = Affine(**AFFINE, **pad)._plane_options()
    return o, draw  # fmt: skip


def stage_name(name):
    return name.split("(")[0]


def host_call(name, o, v, mask=None):
    import spectramr.data.plane as T
    import spectramr_io as nat
    from spectramr.data.plane.transform import NativeStage, Transform

    if name == "UnitRange":
        return None

    class Shell(NativeStage, Transform):
        _plane_stage = stage_name(name)

        def _plane_options(self):
            return {k: w for k, w in o.items()}

    st = Shell()

    def run():
        s = T.Subject(input=T.ScalarImage(tensor=v), file_id="p0", slice_index=0)
        with T.draw_scope("p0", pass_index=0, seed=ROOT):
            if mask is not None:  # the masked shells hand the native stage their masks
                return nat.plane_stage_apply(st, s, {"masks": {"input": mask}})["input"].data
            return st(s)["input"].data

    return run


def torch_call(name, x):
    b = x.shape[0]
    f = x.view(b, -1)
    if name == "Noise":
        return lambda: x + (torch.randn_like(x) * 0.3 + 0.1)
    if name.startswith("Affine"):
        th = torch.eye(3, 4, device=x.device).expand(b, 3, 4).contiguous()
        th[:, :, 3] = 0.01
        def aff():
            grid = F.affine_grid(th, list(x.shape), align_corners=False)
            return F.grid_sample(x, grid, mode="bilinear", align_corners=False)
        return aff
    if name == "Flip":
        return lambda: x.flip(2, 4)
    if name == "Gamma":
        return lambda: x.pow(0.7)
    if name == "RandomBrightness":
        return lambda: x * 1.1
    if name == "RandomContrast":
        return lambda: (f - f.mean(1, keepdim=True)) * 1.1 + f.mean(1, keepdim=True)
    if name in ("ZNormalization", "ZNormalization(stage)"):
        return lambda: (f - f.mean(1, keepdim=True)) / f.std(1, keepdim=True)
    if name == "ZNormalization(masked)":
        m = (x > 0.5).view(b, -1).to(x.dtype)

        def zm():
            n = m.sum(1, keepdim=True)
            mean = (f * m).sum(1, keepdim=True) / n
            sd = ((((f - mean) * m) ** 2).sum(1, keepdim=True) / (n - 1)).sqrt()
            return (f - mean) / sd
        return zm
    if name == "RescaleIntensity(masked)":
        m = (x > 0.5).view(b, -1)

        def rm():  # torch's masked quantile indexes by the mask: a host sync per item
            out = []
            for k in range(b):
                q = torch.quantile(f[k][m[k]], torch.tensor([0.005, 0.995], device=x.device))
                c = f[k].clamp(q[0], q[1])
                out.append((c - c.min()) / (c.max() - c.min()))
            return torch.stack(out)
        return rm
    if name in ("UnitRange", "RescaleIntensity(0,100)"):
        return lambda: (f - f.amin(1, keepdim=True)) / (f.amax(1, keepdim=True) - f.amin(1, keepdim=True))
    if name == "RescaleIntensity":
        def r():
            lo, hi = torch.kthvalue(f, max(1, int(0.005 * f.shape[1])), 1, keepdim=True)[0], \
                torch.kthvalue(f, int(0.995 * f.shape[1]), 1, keepdim=True)[0]
            c = f.clamp(lo, hi)
            return (c - lo) / (hi - lo)
        return r
    if name == "ImageNormalizationTransform":
        def q():
            k = int(0.99 * (f.shape[1] - 1)) + 1
            s = torch.kthvalue(f.abs(), k, 1, keepdim=True)[0].clamp_min(1e-6)
            return (f / s).clamp(0, 1)
        return q
    if name == "Blur":
        r = int(4 * 1.5 + 0.5)
        t = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
        w = torch.exp(-0.5 * (t / 1.5) ** 2)
        w = w / w.sum()
        def blur():
            y = x
            for ax in range(3):
                shape = [1, 1, 1, 1, 1]
                shape[2 + ax] = 2 * r + 1
                pad = [0] * 6
                pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
                y = F.conv3d(F.pad(y.view(-1, 1, *y.shape[2:]), pad, mode="replicate"),
                             w.view(shape)).view(x.shape)
            return y
        return blur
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
    p.add_argument("--rounds", type=int, default=2)
    args = p.parse_args()
    nat = load_native()
    if nat is None:
        raise SystemExit(1)
    from spectramr_io import gpu, gpu_stage

    device = resolve_device(args.device)
    gpu.init()
    rec = Recorder("transform_cuda_intensity", device)
    print(f"gpu {torch.cuda.get_device_name(device)}")
    c, nx, ny, nz = args.shape
    for b in args.batches:
        g = torch.Generator().manual_seed(b)
        v = torch.rand((b, c, nx, ny, nz), generator=g) + 0.05
        xt = v.to(device)
        out = torch.empty_like(xt)
        nbytes = 2 * v.numel() * 4
        for name in args.ops:
            o, draw = options(name)
            sn = stage_name(name)
            params = f"B={b} {c}x{nx}x{ny}x{nz}"
            kw = {"seeds": [nat.plane_draw_seed(ROOT, 0, "p0", sn, "0")] * b} if draw else {}
            batch = {"input": xt}
            if "(masked)" in name:
                batch["input.mask"] = xt > 0.5
            if name in STAGED:
                fn = lambda: gpu_stage.stage(sn, batch, o, image="input")  # noqa: E731
            else:
                fn = lambda: gpu.transform(sn, xt, o, out=out, **kw)  # noqa: E731
            st = bench(fn, on_cuda=True, warmup=5, reps=args.reps, items=b, bytes_moved=nbytes)
            rec.add(f"{name}/cuda", params, st)
            tc = torch_call(name, xt)
            if tc is not None:
                rec.add(f"{name}/torch_cuda", params,
                        bench(tc, on_cuda=True, warmup=3, reps=args.reps, items=b))
            if b != 1:
                continue
            hf = None
            # Interleaved rounds: one multi-thread run on a shared node can be off by 2x.
            for rnd in range(args.rounds):
                for t in args.threads:
                    os.environ["RAYON_NUM_THREADS"] = str(t)
                    hm = (v[0] > 0.5) if "(masked)" in name else None
                    hf = host_call(name, o, v[0].clone(), hm)
                    if hf is None:
                        break
                    hs = bench(hf, on_cuda=False, warmup=1, reps=args.host_reps, items=1)
                    rec.add(f"{name}/host t={t} r{rnd}", params, hs)
            if hf is not None:
                ref = hf().numpy()
                r = fn()
                got = (r["input"] if name in STAGED else out)[0].cpu().numpy()
                fin = np.isfinite(ref)
                err = float(np.abs(got[fin] - ref[fin]).max() / np.abs(ref[fin]).max())
                gi = got.view(np.int32).astype(np.int64)
                ri = ref.view(np.int32).astype(np.int64)
                same = np.isfinite(got) & fin & (np.sign(got) == np.sign(ref))
                ulp = int(np.abs(gi - ri)[same].max()) if same.any() else 0
                nf = bool((np.isnan(got) == np.isnan(ref)).all() and (np.isinf(got) == np.isinf(ref)).all())
                print(f"  parity {name}: rel {err:.3e}, max ulp {ulp}, non-finite positions equal "
                      f"{nf}, {(got != ref).sum()} voxels not bitwise")


if __name__ == "__main__":
    main()
