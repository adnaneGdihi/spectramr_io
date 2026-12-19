"""The project's own normalisation functions on synthetic complex k-space.

Percentile normalisation needs a quantile (sort/selection over every element), so it is the
likely cost centre; the log compressions and z-score/min-max are elementwise or a reduction.
"""

import math

import torch
from _harness import Recorder, bench, parse_args, resolve_device
from spectramr.data.normalization.image_math import (
    normalize_minmax,
    normalize_percentile,
    normalize_zscore,
)
from spectramr.data.normalization.kspace_log import compress_kspace_log
from spectramr.data.normalization.kspace_scale import normalize_kspace_robust

SHAPES = [(8, 256, 256), (8, 320, 320)]  # (coils, H, W)


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    rec = Recorder("normalization_ops", device)
    kw = {"warmup": args.warmup, "reps": args.reps}
    ops = {
        "normalize_percentile (real)": lambda x: normalize_percentile(x.abs()),
        "normalize_percentile (complex)": lambda x: normalize_percentile(x, clamp=False),
        "normalize_kspace_robust": lambda x: normalize_kspace_robust(x),
        "normalize_kspace_robust+log": lambda x: normalize_kspace_robust(x, log_scaling=True),
        "compress_kspace_log": lambda x: compress_kspace_log(x),
        "normalize_zscore (real)": lambda x: normalize_zscore(x.abs()),
        "normalize_minmax (real)": lambda x: normalize_minmax(x.abs()),
    }
    for shape in SHAPES:
        tag, moved = "x".join(map(str, shape)), math.prod(shape) * 8 * 2
        x = torch.randn(*shape, dtype=torch.complex64)
        saved = torch.get_num_threads()
        for name, op in ops.items():
            for t in sorted({1, saved}):
                torch.set_num_threads(t)
                rec.add(
                    f"{name} cpu {t}thr",
                    tag,
                    bench(lambda: op(x), on_cuda=False, bytes_moved=moved, **kw),
                )
            torch.set_num_threads(saved)
            if device.type == "cuda":
                xg = x.to(device)
                rec.add(
                    f"{name} cuda",
                    tag,
                    bench(lambda: op(xg), on_cuda=True, bytes_moved=moved, **kw),
                )


if __name__ == "__main__":
    main()
