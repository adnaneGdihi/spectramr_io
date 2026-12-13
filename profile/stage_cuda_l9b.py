"""Time the CUDA `KSpaceNormalizationTransform` and `RetrospectiveImageUndersampling` against the
host stage through the plane.

``--side cuda``: the device stage on a ``(B, *shape)`` batch (CUDA events, warm, median) per
``--batches``. ``--side host``: the host stage on one item at ``--threads``, which is fixed per
process (the plane reads ``RAYON_NUM_THREADS`` once), so each thread count is its own run.
"""

import argparse
import os
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--side", choices=["cuda", "host"], required=True)
p.add_argument("--device", default="cuda")
p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
p.add_argument("--threads", type=int, default=1)
p.add_argument("--reps", type=int, default=30)
p.add_argument("--host-reps", type=int, default=5)
args = p.parse_args()
os.environ["RAYON_NUM_THREADS"] = str(args.threads)

import torch  # noqa: E402
from _harness import Recorder, bench, load_native, resolve_device  # noqa: E402

KN = {"percentile": 0.99, "eps": 1e-6, "log_scaling": False, "center_fraction": 0.08,
      "scale_domain": "kspace", "phase_encode_axis": -1, "scale_reference": "target",
      "patch_dims": "owner_magnitude_shape"}  # fmt: skip
US = {"acceleration": 4.0, "center_fraction": 0.08, "mask_type": "equispaced", "image_key": "input"}
CASES = [
    ("KSpaceNormalizationTransform", "kspace", KN, (16, 320, 320, 1), torch.complex64),
    ("KSpaceNormalizationTransform", "kspace", KN | {"log_scaling": True}, (16, 320, 320, 1),
     torch.complex64),  # fmt: skip
    ("KSpaceNormalizationTransform", "kspace", KN | {"scale_domain": "image"}, (16, 320, 320, 1),
     torch.complex64),  # fmt: skip
    ("KSpaceNormalizationTransform", "kspace", KN | {"scale_domain": "acs"}, (16, 320, 320, 1),
     torch.complex64),  # fmt: skip
    ("RetrospectiveImageUndersampling", "input", US, (1, 320, 320, 16), torch.float32),
]


def _x(shape, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g, dtype=torch.float32)
    return torch.complex(x, torch.roll(x, 1, -1)) if dtype.is_complex else x.abs()


def _label(name, opts):
    if name.startswith("KSpace"):
        return f"{opts['scale_domain']}{' log' if opts['log_scaling'] else ''}"
    return opts["mask_type"]


def _shell(name, options):
    from spectramr.data.plane.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(options)

    return Shell()


def main() -> None:
    if load_native() is None:
        sys.exit(1)
    import spectramr.data.plane as T

    device = resolve_device(args.device)
    rec = Recorder("stage_cuda_l9b", device)
    for name, key, opts, shape, dt in CASES:
        dims = "x".join(map(str, shape))
        if args.side == "host":
            v, st = _x(shape, dt), _shell(name, opts)
            fn = lambda: st(T.Subject(**{key: T.ScalarImage(tensor=v)}, file_id="p0"))  # noqa: E731
            hs = bench(fn, on_cuda=False, warmup=1, reps=args.host_reps, items=1)
            rec.add(f"{name}/host t={args.threads}", f"{_label(name, opts)} {dims}", hs)
            continue
        from spectramr_io import gpu, gpu_stage

        gpu.init()
        for b in args.batches:
            xt = _x((b, *shape), dt).to(device)
            batch = {key: xt, "file_id": ["p0"] * b}
            fn = lambda: gpu_stage.stage(name, batch, opts, image=key)  # noqa: E731
            nb = 2 * xt.numel() * xt.element_size()
            st = bench(fn, on_cuda=True, warmup=5, reps=args.reps, items=b, bytes_moved=nb)
            rec.add(f"{name}/cuda", f"{_label(name, opts)} B={b} {dims}", st)


if __name__ == "__main__":
    main()
