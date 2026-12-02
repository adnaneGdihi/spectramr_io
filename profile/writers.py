"""Artifact writers: what a snapshot/checkpoint costs the *training step* inline vs off-thread.

The figure of merit is the step-path stall, not total write time: an async writer moves the
serialisation and disk I/O to a thread, leaving only a non_blocking D2H copy on the step.
safetensors is already a Rust core, so the lever is threading, not a faster serializer.
"""

import io
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from _harness import RESULTS, Recorder, bench, parse_args, resolve_device, summarize
from PIL import Image
from safetensors.torch import save_file

SHAPE, COUNT = (4, 256, 256), 8  # 8 MiB payload


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    rec = Recorder("writers", device)
    scratch = RESULTS / "_scratch"
    scratch.mkdir(exist_ok=True)
    kw = {"warmup": args.warmup, "reps": args.reps}
    payload = {f"t{i}": torch.randn(SHAPE, device=device) for i in range(COUNT)}
    host = {k: v.cpu().contiguous() for k, v in payload.items()}
    size = sum(v.numel() * 4 for v in host.values())
    tag = f"{COUNT}x{'x'.join(map(str, SHAPE))}"

    rec.add(
        "safetensors inline (D2H+save)",
        tag,
        bench(
            lambda: save_file({k: v.cpu() for k, v in payload.items()}, scratch / "a.st"),
            on_cuda=False,
            bytes_moved=size,
            **kw,
        ),
    )
    rec.add(
        "safetensors save (host only)",
        tag,
        bench(lambda: save_file(host, scratch / "b.st"), on_cuda=False, bytes_moved=size, **kw),
    )

    pool = ThreadPoolExecutor(max_workers=1)
    pinned = (
        {k: torch.empty_like(v, device="cpu").pin_memory() for k, v in payload.items()}
        if device.type == "cuda"
        else host
    )

    def submit():
        for k, v in payload.items():
            pinned[k].copy_(v, non_blocking=True)
        ev = torch.cuda.Event() if device.type == "cuda" else None
        if ev:
            ev.record()

        def write():
            if ev:
                ev.synchronize()
            save_file(pinned, scratch / "c.st")

        return pool.submit(write)

    stalls = []
    for i in range(args.warmup + args.reps):
        t0 = time.perf_counter_ns()
        fut = submit()
        if i >= args.warmup:
            stalls.append((time.perf_counter_ns() - t0) / 1e6)
        fut.result()  # drain outside the timed region so the queue never grows
    rec.add("safetensors async (stall only)", tag, summarize(stalls))
    pool.shutdown()

    stats = {f"m{i}": float(i) for i in range(2000)}
    rec.add(
        "json.dump 2000 scalars",
        "2000",
        bench(lambda: (scratch / "s.json").write_text(json.dumps(stats)), on_cuda=False, **kw),
    )

    # Smooth structure plus mild noise (compressible like an MRI magnitude), not pure noise.
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 256), torch.linspace(-1, 1, 256), indexing="ij")
    smooth = torch.exp(-(xx**2 + yy**2) * 3) * 230 + torch.rand(256, 256) * 8
    img = Image.fromarray(smooth.clamp(0, 255).to(torch.uint8).numpy())
    for lvl in (1, 6, 9):
        sink = io.BytesIO()
        img.save(sink, "PNG", compress_level=lvl)
        n = sink.tell()
        rec.add(
            f"PIL PNG compress_level={lvl}",
            f"256x256 {n}B",
            bench(lambda: img.save(io.BytesIO(), "PNG", compress_level=lvl), on_cuda=False, **kw),
        )
    shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
