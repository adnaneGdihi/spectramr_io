"""Can a pinned slot pool beat today's collate -> pin -> H2D path? (P5 step 1).

Today, on the queue route (``num_workers=0``, ``pin_memory=True``), the main thread runs
``ImageCollateStrategy.collate`` (``torch.stack`` into pageable memory), then the
DataLoader pins the batch (a second full copy into a buffer from torch's caching host
allocator), then the step issues ``.to(device, non_blocking=True)``. Variants, all
ending with every copy landed on the device:
  A  today: collate -> pin_memory -> H2D
  B  collate stacks straight into a fresh pinned buffer from torch's caching host
     allocator (no own pool) -> H2D
  C  collate stacks into a recycled pinned slot of an own pool (event wait before
     reuse) -> H2D
B vs C says whether an own pool adds anything over torch's allocator.
"""

from __future__ import annotations

import time

import torch
from _harness import Recorder, parse_args, resolve_device, summarize
from spectramr.data.collation.strategies import ImageCollateStrategy
from torch.utils.data._utils.pin_memory import pin_memory

SHAPES = {
    "kspace 8x4x256x256 c64 + target 8x1x256x256 f32": (
        8,
        {"kspace": ((4, 256, 256), torch.complex64), "target": ((1, 256, 256), torch.float32)},
    ),
    "image 16x1x256x256 f32 x2": (
        16,
        {"input": ((1, 256, 256), torch.float32), "target": ((1, 256, 256), torch.float32)},
    ),
    # Queue-route modes from the corpus census: patch [256,256,1] x batch 4 (383 arms),
    # [320,320,1] x 4 (122 arms); input 2 channels (real/imag), target 1.
    "queue 4x(2+1)x256x256x1 f32": (
        4,
        {"input": ((2, 256, 256, 1), torch.float32), "target": ((1, 256, 256, 1), torch.float32)},
    ),
    "queue 4x(2+1)x320x320x1 f32": (
        4,
        {"input": ((2, 320, 320, 1), torch.float32), "target": ((1, 320, 320, 1), torch.float32)},
    ),
    "patch 4x2x64x64x1 f32 x2": (
        4,
        {"input": ((2, 64, 64, 1), torch.float32), "target": ((2, 64, 64, 1), torch.float32)},
    ),
}


def wall(fn, warmup: int, reps: int, nbytes: int) -> dict:
    out = []
    for i in range(warmup + reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        if i >= warmup:
            out.append((time.perf_counter_ns() - t0) / 1e6)
    return summarize(out, bytes_moved=nbytes)


def cpu_only(fn, warmup: int, reps: int, nbytes: int) -> dict:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        out.append((time.perf_counter_ns() - t0) / 1e6)
    return summarize(out, bytes_moved=nbytes)


def main() -> None:
    args = parse_args(__doc__)
    torch.set_num_threads(1)  # one intra-op thread per training process, as main.py sets
    device = resolve_device(args.device)
    rec = Recorder("pinned_slot_pool", device)
    kw = {"warmup": args.warmup, "reps": args.reps}
    collate = ImageCollateStrategy().collate
    for tag, (n, spec) in SHAPES.items():
        samples = [{k: torch.randn(s, dtype=dt) for k, (s, dt) in spec.items()} for _ in range(n)]
        nbytes = sum(n * torch.Size(s).numel() * dt.itemsize for s, dt in spec.values())
        ref = collate(samples)

        rec.add(
            "cpu: collate (stack)", tag, cpu_only(lambda: collate(samples), **kw, nbytes=nbytes)
        )
        rec.add(
            "cpu: pin_memory(batch)", tag, cpu_only(lambda: pin_memory(ref), **kw, nbytes=nbytes)
        )

        def stack_into(alloc):
            out = {}
            for k in spec:
                t = [d[k] for d in samples]
                out[k] = torch.stack(t, out=alloc(k, (n, *t[0].shape), t[0].dtype))
                assert bool(torch.isfinite(out[k].sum()))  # collate's validate_nans pass
            return out

        def fresh_pinned(_k, shape, dt):
            return torch.empty(shape, dtype=dt, pin_memory=True)

        rec.add(
            "cpu: stack into fresh pinned",
            tag,
            cpu_only(lambda: stack_into(fresh_pinned), **kw, nbytes=nbytes),
        )
        if device.type != "cuda":
            continue

        def h2d(batch):
            return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        slots = [
            {k: torch.empty((n, *s), dtype=dt, pin_memory=True) for k, (s, dt) in spec.items()}
            for _ in range(2)
        ]
        events: list = [None, None]
        cursor = [0]

        def pooled():
            i = cursor[0] = (cursor[0] + 1) % 2
            if events[i] is not None:
                events[i].synchronize()
            out = h2d(stack_into(lambda k, _s, _d: slots[i][k]))
            events[i] = torch.cuda.Event()
            events[i].record()
            return out

        for name, fn in (
            ("A today: collate,pin,H2D", lambda: h2d(pin_memory(collate(samples)))),
            ("B stack->fresh pinned,H2D", lambda: h2d(stack_into(fresh_pinned))),
            ("C stack->pool slot,H2D", pooled),
            ("H2D alone (pinned src)", lambda: h2d(slots[0])),
        ):
            got = fn()
            torch.cuda.synchronize()
            for k in spec:
                assert torch.equal(got[k].cpu(), ref[k]), f"{name}: {k} differs from collate"
            rec.add(name, tag, wall(fn, **kw, nbytes=nbytes))
        loader_e2e(rec, tag, samples, collate, stack_into, fresh_pinned, h2d, kw, nbytes)


def loader_e2e(rec, tag, samples, collate, stack_into, fresh_pinned, h2d, kw, nbytes) -> None:
    """The same comparison through a real DataLoader iterator (num_workers=0, queue route)."""
    from torch.utils.data import DataLoader

    n = len(samples)
    data = samples * 8  # eight batches per pass, the same sample objects

    def fused(_batch):
        return stack_into(fresh_pinned)

    for name, dl in (
        ("E2E A: pin_memory=True", DataLoader(data, n, collate_fn=collate, pin_memory=True)),
        ("E2E B: collate into pinned", DataLoader(data, n, collate_fn=fused, pin_memory=False)),
    ):

        def one_pass(dl=dl):
            for batch in dl:
                h2d(batch)

        stats = wall(one_pass, **kw, nbytes=8 * nbytes)
        stats = {**stats, "median_ms": stats["median_ms"] / 8, "min_ms": stats["min_ms"] / 8}
        rec.add(name + " /batch", tag, stats)


if __name__ == "__main__":
    main()
