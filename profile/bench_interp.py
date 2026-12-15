"""Time the CUDA interpolate and grid_sample kernels against torch on the same device.

``resample:interpolate`` bilinear float32 and float64 and bicubic float32 on ``(1, C, 256, 256)``
upsampled to 384 x 384, and ``resample:grid_sample`` bilinear float32 with a rotated ``(1, 384, 384,
2)`` grid, each at C = 1 and C = 16. CUDA events, warm, median; the output allocation is inside
the timed call for both sides.
"""

import math

import torch
import torch.nn.functional as F
from _harness import Recorder, bench, load_native, parse_args, resolve_device

H = W = 256
HO = WO = 384


def _grid(device):
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, HO, device=device), torch.linspace(-1, 1, WO, device=device),
        indexing="ij",
    )  # fmt: skip
    a = math.radians(7.0)
    gx, gy = xs * math.cos(a) - ys * math.sin(a), xs * math.sin(a) + ys * math.cos(a)
    return torch.stack([gx, gy], -1)[None].contiguous()


def main() -> None:
    args = parse_args(__doc__)
    if load_native() is None:
        raise SystemExit(1)
    from spectramr_io import gpu
    from spectramr_io import dispatch

    device = resolve_device(args.device)
    if device.type != "cuda":
        raise SystemExit("bench_interp times the CUDA kernels; pass --device cuda")
    gpu.init()
    rec = Recorder("interp", device)
    grid = _grid(device)
    for c in (1, 16):
        planes = c * HO * WO
        for dt in (torch.float32, torch.float64):
            x = torch.rand((1, c, H, W), device=device, dtype=dt)
            for mode in ("bilinear", "bicubic"):
                if mode == "bicubic" and dt != torch.float32:
                    continue
                kw = {"size": (HO, WO), "mode": mode, "align_corners": False}
                params = f"C={c} {str(dt).removeprefix('torch.')}"
                nbytes = (c * H * W + planes) * x.element_size()
                for name, fn in (
                    (f"{mode}/spectramr_io", lambda: dispatch.op("resample:interpolate", x, **kw)),
                    (f"{mode}/torch", lambda: F.interpolate(x, **kw)),
                ):
                    rec.add(name, params, bench(fn, on_cuda=True, warmup=args.warmup,
                                                reps=args.reps, bytes_moved=nbytes, items=planes))  # fmt: skip
        x = torch.rand((1, c, H, W), device=device)
        for name, fn in (
            ("grid_sample/spectramr_io", lambda: dispatch.op("resample:grid_sample", x, grid)),
            ("grid_sample/torch", lambda: F.grid_sample(x, grid, "bilinear", "zeros", False)),
        ):
            rec.add(name, f"C={c} float32", bench(fn, on_cuda=True, warmup=args.warmup,
                                                  reps=args.reps, items=planes))  # fmt: skip


if __name__ == "__main__":
    main()
