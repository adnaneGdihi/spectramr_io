"""Time the device Fisher-Yates permutation, the owner-ruled P100 and V100 decision benchmark.

    python tests/bench/bench_device_perm.py [--sizes N,..] [--batches B,..] [--reps 20] [--json F]

One thread draws one permutation (`gpu_draw_perm`, bitwise `Stream::permutation_into`), so the
time grows with N and the batch fills the device only from a few hundred chains. Each cell is
the median of `--reps` launches between CUDA events after a warm-up. Every cell is first checked
to hold permutations of 0..N-1 (bitwise equality with the host is `cargo test --features cuda
backend::cuda::masks`), so a number is never printed for a broken kernel. The key-sort
alternative is timed on the same cells as `torch.argsort` of uniform float32 keys (the cost
floor of a sort-based permutation, not a bitwise twin).
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
from spectramr_io import gpu, masks

SIZES = (256, 1024, 4096, 16384, 65536)
BATCHES = (1, 4, 16, 64)


def _events(fn, reps: int) -> float:
    """Median milliseconds of `fn` between CUDA events."""
    fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b))
    return statistics.median(out)


def cell(n: int, batch: int, reps: int, check: bool) -> dict:
    dev = torch.cuda.current_device()
    stream = torch.cuda.current_stream().cuda_stream
    g = torch.Generator().manual_seed(n * 131 + batch)
    seeds = torch.randint(0, 2**62, (batch,), generator=g, dtype=torch.int64).cuda()
    indices = torch.arange(batch, dtype=torch.int64).cuda()
    out = torch.empty((batch, n), dtype=torch.int32, device="cuda")

    def fd() -> None:
        masks.gpu_draw_perm(
            dev, stream, seeds.data_ptr(), indices.data_ptr(), out.data_ptr(), n, batch
        )

    keys = torch.empty((batch, n), dtype=torch.float32, device="cuda")

    def sort() -> None:
        keys.uniform_()
        keys.argsort(dim=1)

    fd()
    torch.cuda.synchronize()
    if check:  # bitwise equality with the host is the Rust test's job; here: a permutation
        rows = out.sort(dim=1).values
        assert (rows == torch.arange(n, dtype=torch.int32, device="cuda")).all(), (n, batch)
    fy, ks = _events(fd, reps), _events(sort, reps)
    return {
        "n": n,
        "batch": batch,
        "fisher_yates_ms": fy,
        "key_sort_ms": ks,
        "fy_per_perm_us": 1e3 * fy / batch,
        "sort_per_perm_us": 1e3 * ks / batch,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--batches", default=",".join(map(str, BATCHES)))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--json")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    if not torch.cuda.is_available() or not gpu.available():
        raise SystemExit("needs a CUDA device and a --features cuda build")
    gpu.init()
    name = torch.cuda.get_device_name()
    rows = []
    major, minor = torch.cuda.get_device_capability()
    print(f"# {name}  sm_{major}{minor}")
    print(
        f"{'N':>7} {'batch':>5} {'FY ms':>9} {'sort ms':>9} {'FY us/perm':>11} {'sort us/perm':>13}"
    )
    for n in map(int, a.sizes.split(",")):
        for b in map(int, a.batches.split(",")):
            r = cell(n, b, a.reps, not a.no_check)
            rows.append(r)
            print(
                f"{n:>7} {b:>5} {r['fisher_yates_ms']:>9.3f} {r['key_sort_ms']:>9.3f} "
                f"{r['fy_per_perm_us']:>11.1f} {r['sort_per_perm_us']:>13.1f}"
            )
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"device": name, "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
