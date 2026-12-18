"""Where the host time of one CUDA interpolate / grid_sample call goes.

Each call is timed on the host without a device wait (calls queued, one synchronise at the end), so
the figure is the enqueue cost the GPU waits for when a call is small. torch's own call and the
pieces of ours are timed the same way: the dispatcher, the ``__cuda_array_interface__`` reads, the
output allocation. A cProfile of the call lists the Python functions by cumulative time.
"""

import cProfile
import pstats
import time

import torch
import torch.nn.functional as F
from _harness import load_native, parse_args, resolve_device

N = 2000


def host_us(fn):
    for _ in range(50):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / N * 1e6


def main() -> None:
    args = parse_args(__doc__)
    if load_native() is None:
        raise SystemExit(1)
    from spectramr_io import dispatch, gpu

    device = resolve_device(args.device)
    gpu.init()
    x = torch.rand((1, 1, 256, 256), device=device)
    grid = torch.rand((1, 384, 384, 2), device=device) * 2 - 1
    kw = {"size": (384, 384), "mode": "bilinear", "align_corners": False}
    from spectramr_io import _native, resample_ops

    frame = dispatch.frame(device)
    o = torch.empty((1, 1, 384, 384), device=device)
    xs = list(x.shape)
    rows = {
        "spectramr_io interpolate": lambda: dispatch.op("resample:interpolate", x, **kw),
        "torch interpolate": lambda: F.interpolate(x, **kw),
        "spectramr_io grid_sample": lambda: dispatch.op("resample:grid_sample", x, grid),
        "torch grid_sample": lambda: F.grid_sample(x, grid, "bilinear", "zeros", False),
        "_native.gpu_interpolate only": lambda: _native.gpu_interpolate(
            *frame, x, o, xs, [384, 384], "bilinear", "float32", False
        ),
        "resample_interpolate_cuda": lambda: resample_ops.resample_interpolate_cuda(
            x, size=(384, 384), mode="bilinear", align_corners=False, frame=frame
        ),
        "dispatch.op (all layers)": lambda: dispatch.op("resample:interpolate", x, **kw),
        "x.detach().contiguous()": lambda: x.detach().contiguous(),
        "dispatch.device_of": lambda: dispatch.device_of(x, op="o"),
        "torch.empty only": lambda: torch.empty((1, 1, 384, 384), device=device),
        "x.__cuda_array_interface__": lambda: x.__cuda_array_interface__,
        "dispatch.frame(device)": lambda: dispatch.frame(device),
        "dispatch.require_cuda": lambda: dispatch.require_cuda(x, op="resample:interpolate"),
    }
    for name, fn in rows.items():
        print(f"{name:<30} {host_us(fn):8.1f} us per call (host, queued)")
    prof = cProfile.Profile()
    fn = rows["spectramr_io interpolate"]
    prof.enable()
    for _ in range(500):
        fn()
    prof.disable()
    torch.cuda.synchronize()
    pstats.Stats(prof).sort_stats("cumulative").print_stats(14)


if __name__ == "__main__":
    main()
