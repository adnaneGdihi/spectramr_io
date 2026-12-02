"""|z| of a complex64 k-space batch: Python loop vs numpy vs torch (MKL / CUDA) vs Rust.

Bytes moved per element: 8 read (complex64) + 4 written (float32). An elementwise op this
simple is memory-bound, so GB/s against the machine's DRAM bandwidth is the figure of merit.
"""

import math

import numpy as np
import torch
from _harness import Recorder, bench, load_native, parse_args, resolve_device

SHAPES = [(2, 8, 128, 128), (4, 8, 256, 256)]  # (B, coils, H, W): 2 MiB and 16 MiB in
PY_LOOP_ELEMS = 4096  # a pure-Python loop over the full tensor would take minutes


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    native, rec = load_native(), Recorder("kspace_magnitude", device)
    kw = {"warmup": args.warmup, "reps": args.reps}
    for shape in SHAPES:
        n, tag = math.prod(shape), "x".join(map(str, shape))
        moved = n * 12
        xt = torch.randn(*shape, dtype=torch.complex64)
        xn = xt.numpy()

        flat = xn.reshape(-1)[:PY_LOOP_ELEMS].tolist()
        rec.add(
            "python loop (4096 elems)",
            tag,
            bench(
                lambda: [math.hypot(c.real, c.imag) for c in flat],
                on_cuda=False,
                bytes_moved=PY_LOOP_ELEMS * 12,
                **kw,
            ),
        )
        rec.add(
            "numpy np.abs", tag, bench(lambda: np.abs(xn), on_cuda=False, bytes_moved=moved, **kw)
        )

        saved = torch.get_num_threads()
        for t in sorted({1, max(1, saved // 2), saved}):
            torch.set_num_threads(t)
            rec.add(
                f"torch cpu (MKL, {t} thr)",
                tag,
                bench(lambda: xt.abs(), on_cuda=False, bytes_moved=moved, **kw),
            )
        torch.set_num_threads(saved)

        if native is not None:
            out = np.empty(shape, dtype=np.float32)
            rec.add(
                f"rust magnitude (alloc, {native.num_threads()} thr)",
                tag,
                bench(lambda: native.magnitude(xn), on_cuda=False, bytes_moved=moved, **kw),
            )
            rec.add(
                f"rust magnitude_into ({native.num_threads()} thr)",
                tag,
                bench(
                    lambda: native.magnitude_into(xn, out), on_cuda=False, bytes_moved=moved, **kw
                ),
            )

        if device.type == "cuda":
            xg = xt.to(device)
            rec.add(
                "torch cuda (resident)",
                tag,
                bench(lambda: xg.abs(), on_cuda=True, bytes_moved=moved, **kw),
            )
            rec.add(
                "torch cuda (H2D+abs+D2H)",
                tag,
                bench(lambda: xt.to(device).abs().cpu(), on_cuda=False, bytes_moved=moved, **kw),
            )


if __name__ == "__main__":
    main()
