"""Time L9c's CUDA Subject stages (gathers, layout, coils, the foreground mask) against the host
stage and torch.

Per stage on ``(B, C, 256, 256, 96)`` (complex64 coil data for the coil stages): the device
(``gpu_stage.stage``, CUDA events, warm, median, allocation of the outputs included), the same
movement as torch ops on the device, and the host stage through the plane at ``--threads`` for
B = 1, in two interleaved rounds. A case whose input and output do not fit on the device is
skipped with what it needs (``footprint``), not run into an out-of-memory error.
"""

import argparse
import os

import torch
import torch.nn.functional as F
from _harness import Recorder, bench, device_room, load_native, resolve_device

ROOT = 13
C = 8


def _stage(name, o):
    from spectramr_io import plane_stage_apply
    from spectramr_io.subjects.transform import NativeStage, Transform

    class Shell(NativeStage, Transform):
        _plane_stage = name

        def _plane_options(self):
            return dict(o)

    if name == "FixedScale":  # a dataset-level stage: built from the options it is handed
        return lambda s: plane_stage_apply(Shell(), s, overrides=dict(o))
    return Shell()


def cases(nx, ny, nz):
    h, w = nx // 8, ny // 8
    return {
        "Crop": ({"bounds": (h, h, w, w, 4, 4), "include": None, "exclude": None}, "f",
                 lambda x: x[:, :, h:nx - h, w:ny - w, 4:nz - 4].contiguous()),
        "Pad": ({"bounds": (8, 8, 8, 8, 2, 2), "padding_mode": 0, "include": None,
                 "exclude": None}, "f", lambda x: F.pad(x, (2, 2, 8, 8, 8, 8))),
        "PadReflect": ({"bounds": (8, 8, 8, 8, 2, 2), "padding_mode": "reflect",
                        "include": None, "exclude": None}, "f",
                       lambda x: F.pad(x, (2, 2, 8, 8, 8, 8), mode="reflect")),
        "FixedScale": ({"keys": ["input"], "divisor": 255.0, "precision": "single",
                        "compute": None}, "u8", lambda x: x.float() / 255.0),
        "SlabToChannel": ({"include": ["input"], "flatten_when": "depth_above_one"}, "f",
                          lambda x: x.permute(0, 1, 4, 2, 3).reshape(x.shape[0], -1, nx, ny, 1)
                          .contiguous()),
        "ComplexToRealTransform": ({"keys": ["input"], "interleave": True,
                                    "interleaved_dtype": "float32"}, "c",
                                   lambda x: torch.view_as_real(x).permute(0, 1, 5, 2, 3, 4)
                                   .reshape(x.shape[0], -1, nx, ny, nz).contiguous()),
        "CoilSubset": ({"keep": [0, 2, 3, 5], "reference": "subset", "non_coil_keys": []}, "c",
                       lambda x: x * torch.tensor([1, 0, 1, 1, 0, 1, 0, 0], dtype=torch.float32,
                                                  device=x.device).view(1, C, 1, 1, 1)),
        "ForegroundMaskExtractor": ({"source_image": "input", "mask_name": "mask",
                                     "threshold": 0.1}, "f", _foreground),
    }  # fmt: skip


def _foreground(x):
    """torch's form of the mask (every lane of a rand input is positive)."""
    m = x[:, :1].abs()
    q = torch.quantile(m.flatten(1), 0.99, dim=1).clamp_min(1e-6)
    return (m > 0.1 * q.view(-1, 1, 1, 1, 1)).to(x.dtype)


def footprint(v, tc) -> int:
    """Device bytes one case holds: its input and one output (the stage's and torch's have the
    same shape, and each call's output is freed before the next). Torch's transient buffers are
    not counted; should they tip a case over, torch still raises. At B=32 a coil case is 12 GiB
    in plus 12 GiB out, more than a 16 GB P100 holds."""
    x = torch.empty(v.shape, dtype=v.dtype, device="meta")
    out = tc(x)
    return x.numel() * x.element_size() + out.numel() * out.element_size()


# The entry a stage writes, when it is not the image it reads.
OUT = {"ForegroundMaskExtractor": "mask"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    p.add_argument("--shape", type=int, nargs=3, default=[256, 256, 96])
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--host-reps", type=int, default=5)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--ops", nargs="*", default=None)
    args = p.parse_args()
    nat = load_native()
    if nat is None:
        raise SystemExit(1)
    import spectramr.data.plane as T
    from spectramr_io import gpu, gpu_stage

    device = resolve_device(args.device)
    gpu.init()
    rec = Recorder("stage_cuda_layout", device)
    print(f"gpu {torch.cuda.get_device_name(device)}")
    nx, ny, nz = args.shape
    table = cases(nx, ny, nz)
    for b in args.batches:
        g = torch.Generator().manual_seed(b)
        for name in args.ops or list(table):
            o, kind, tc = table[name]
            stage = "Pad" if name == "PadReflect" else name
            if kind == "c":
                v = torch.complex(torch.rand((b, C, nx, ny, nz), generator=g),
                                  torch.rand((b, C, nx, ny, nz), generator=g))  # fmt: skip
            elif kind == "u8":
                v = torch.randint(0, 256, (b, 1, nx, ny, nz), generator=g, dtype=torch.uint8)
            else:
                v = torch.rand((b, 1, nx, ny, nz), generator=g)
            params = f"B={b} {tuple(v.shape[1:])} {v.dtype}"
            x = None  # the last case's input is freed before this one is copied in
            need, room = footprint(v, tc), device_room(device)
            if need > room:
                why = f"needs {need / 2**30:.2f} GiB, {room / 2**30:.2f} GiB free"
                rec.skip(f"{name}/cuda", params, why)
                rec.skip(f"{name}/torch_cuda", params, why)
                continue
            x = v.to(device)

            def fn(o=o, stage=stage):  # reads x late, so it does not keep an old input alive
                return gpu_stage.stage(stage, {"input": x}, o, image="input")

            rec.add(f"{name}/cuda", params, bench(fn, on_cuda=True, warmup=5, reps=args.reps,
                                                  items=b))  # fmt: skip
            rec.add(f"{name}/torch_cuda", params,
                    bench(lambda x=x, tc=tc: tc(x), on_cuda=True, warmup=3, reps=args.reps,
                          items=b))  # fmt: skip
            if b != 1:
                continue
            st = _stage(stage, o)
            for rnd in range(args.rounds):
                for t in args.threads:
                    os.environ["RAYON_NUM_THREADS"] = str(t)

                    def hf(st=st, v=v):
                        s = T.Subject(input=T.ScalarImage(tensor=v[0].clone()), file_id="p0")
                        with T.draw_scope("p0", pass_index=0, seed=ROOT):
                            return st(s)

                    rec.add(f"{name}/host t={t} r{rnd}", params,
                            bench(hf, on_cuda=False, warmup=1, reps=args.host_reps, items=1))
            key = OUT.get(name, "input")
            want = hf()[key].data
            got = fn()[key][0].cpu()
            same = torch.equal(torch.view_as_real(got) if got.is_complex() else got,
                               torch.view_as_real(want) if want.is_complex() else want)
            print(f"  parity {name}: shapes {tuple(got.shape)} {tuple(want.shape)} bitwise {same}")


if __name__ == "__main__":
    main()
