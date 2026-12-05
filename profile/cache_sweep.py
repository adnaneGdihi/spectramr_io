"""Throughput vs working-set size: where the curve falls off tells you the cache hierarchy.

Host-only on purpose (the device flag is accepted for a uniform CLI). Compare the knee
positions with L2 (per core) and L3 printed in the environment stamp: a kernel that is
chunked to stay in L2 holds its GB/s past the point where an unchunked one drops to DRAM.
"""

import numpy as np
import torch
from _harness import Recorder, bench, load_native, parse_args, resolve_device


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    native, rec = load_native(), Recorder("cache_sweep", device)
    torch.set_num_threads(1)  # one core exposes the cache effect instead of aggregate DRAM BW
    if native is not None:
        native.set_num_threads(1)  # same single core, or the Rust column is not comparable
    for log2n in range(12, 25, 2):
        n = 1 << log2n
        tag = f"{n * 8 // 1024} KiB in"
        reps = max(5, min(args.reps * 8, int(2e7 / n) + 5))
        kw = {"warmup": args.warmup, "reps": reps, "bytes_moved": n * 12, "on_cuda": False}
        x = np.random.randn(n).astype(np.float32) + 1j * np.random.randn(n).astype(np.float32)
        x = x.astype(np.complex64)
        xt = torch.from_numpy(x)
        rec.add("numpy np.abs", tag, bench(lambda: np.abs(x), **kw))
        rec.add("torch cpu (1 thr)", tag, bench(lambda: xt.abs(), **kw))
        if native is not None:
            out = np.empty(n, dtype=np.float32)
            rec.add(
                "rust complex_abs_into (1 thr)",
                tag,
                bench(lambda: native.complex_abs_into(x, out), **kw),
            )
        s = x[::2]  # strided view: half the cache-line utilisation per byte fetched
        rec.add(
            "numpy np.abs strided[::2]",
            tag,
            bench(lambda: np.abs(s), **{**kw, "bytes_moved": n * 6}),
        )


if __name__ == "__main__":
    main()
