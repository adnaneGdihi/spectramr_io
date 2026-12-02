"""Collate N host samples and land them on the GPU, split into the parts that cost time.

Three questions, kept apart because the first run of this scenario mixed them up:
  1. CPU fill: stack/copy N samples into a batch buffer (what a parallel Rust fill replaces).
  2. H2D alone: pageable vs pinned source, timed with CUDA events.
  3. Overlap: does a pinned, non_blocking copy on a side stream hide behind GPU compute?
Only (3) tests the design "torch owns pinned memory, the producer just fills it".
"""

import time

import torch
from _harness import Recorder, bench, parse_args, resolve_device, summarize

N, SAMPLE = 16, (8, 128, 128)  # 16 MiB complex64 batch
MATMUL = 2048  # sized so the compute is on the order of the copy


def wall(fn, warmup: int, reps: int) -> dict:
    out = []
    for i in range(warmup + reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        if i >= warmup:
            out.append((time.perf_counter_ns() - t0) / 1e6)
    return summarize(out)


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    rec = Recorder("pinned_collate", device)
    if device.type != "cuda":
        print("skipped: H2D and overlap are only meaningful on an accelerator")
        return
    kw = {"warmup": args.warmup, "reps": args.reps}
    samples = [torch.randn(SAMPLE, dtype=torch.complex64) for _ in range(N)]
    nbytes = N * samples[0].numel() * 8
    tag = f"{N}x{'x'.join(map(str, SAMPLE))}"
    pinned = torch.empty((N, *SAMPLE), dtype=torch.complex64, pin_memory=True)
    pageable = torch.stack(samples)  # a fresh ordinary allocation
    pinned.copy_(pageable)
    assert pinned.is_pinned() and not pageable.is_pinned(), "pinned/pageable setup is wrong"

    def fill_per_sample():
        for i, s in enumerate(samples):
            pinned[i].copy_(s)

    cpu = {**kw, "on_cuda": False, "bytes_moved": nbytes}
    rec.add("1 fill: torch.stack (alloc)", tag, bench(lambda: torch.stack(samples), **cpu))
    rec.add(
        "1 fill: stack(out=pinned)", tag, bench(lambda: torch.stack(samples, out=pinned), **cpu)
    )
    rec.add("1 fill: per-sample copy_", tag, bench(fill_per_sample, **cpu))

    gpu = {**kw, "on_cuda": True, "bytes_moved": nbytes}
    rec.add("2 H2D: pageable", tag, bench(lambda: pageable.to(device), **gpu))
    rec.add(
        "2 H2D: pinned non_blocking",
        tag,
        bench(lambda: pinned.to(device, non_blocking=True), **gpu),
    )

    a = torch.randn(MATMUL, MATMUL, device=device)
    side = torch.cuda.Stream()

    def serial():
        pageable.to(device)  # blocks the host until the copy lands
        (a @ a).sum()

    def overlapped():
        with torch.cuda.stream(side):
            pinned.to(device, non_blocking=True)
        (a @ a).sum()  # default stream, concurrent with the copy
        torch.cuda.current_stream().wait_stream(side)

    rec.add("3 serial: pageable H2D; matmul", tag, wall(serial, **kw))
    rec.add("3 overlap: pinned side-stream || matmul", tag, wall(overlapped, **kw))
    rec.add("3 matmul alone (compute floor)", tag, bench(lambda: (a @ a).sum(), on_cuda=True, **kw))


if __name__ == "__main__":
    main()
