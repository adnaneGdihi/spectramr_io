"""fft2c / ifft2c through the project's own operator: MKL threads vs cuFFT.

This is the baseline Rust must NOT replace (non-negotiable 2 owns the centering and
normalisation semantics). The scenario shows what the optimised back ends already deliver.
"""

import math

import torch
from _harness import Recorder, bench, parse_args, resolve_device
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

SHAPES = [(8, 256, 256), (8, 320, 320)]  # (coils, H, W)


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    rec = Recorder("fft2c_backends", device)
    kw = {"warmup": args.warmup, "reps": args.reps}
    for shape in SHAPES:
        tag, moved = "x".join(map(str, shape)), math.prod(shape) * 16  # read + write complex64
        x = torch.randn(*shape, dtype=torch.complex64)
        assert (ifft2c(fft2c(x)) - x).abs().max() < 1e-4, "fft2c/ifft2c round trip broken"

        saved = torch.get_num_threads()
        for t in sorted({1, saved}):
            torch.set_num_threads(t)
            rec.add(
                f"fft2c cpu (MKL, {t} thr)",
                tag,
                bench(lambda: fft2c(x), on_cuda=False, bytes_moved=moved, **kw),
            )
        torch.set_num_threads(saved)
        rec.add(
            "fft2c->ifft2c cpu",
            tag,
            bench(lambda: ifft2c(fft2c(x)), on_cuda=False, bytes_moved=2 * moved, **kw),
        )

        if device.type == "cuda":
            xg = x.to(device)
            rec.add(
                "fft2c cuda (cuFFT)",
                tag,
                bench(lambda: fft2c(xg), on_cuda=True, bytes_moved=moved, **kw),
            )
            rec.add(
                "fft2c->ifft2c cuda",
                tag,
                bench(lambda: ifft2c(fft2c(xg)), on_cuda=True, bytes_moved=2 * moved, **kw),
            )


if __name__ == "__main__":
    main()
