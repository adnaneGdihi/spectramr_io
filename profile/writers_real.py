"""The project's real writers: checkpoint (sync vs its existing async path), OutputWriter, snapshot PNG.

CheckpointWriter already serialises on a background thread, so the cost a Rust writer could
remove is what stays on the step (`snapshot_to_cpu`) plus whatever the thread loses to the GIL.
"""

import shutil
import time

import torch
from _harness import RESULTS, Recorder, bench, parse_args, resolve_device, summarize
from spectramr.config.schemas.data.outputs import ModeOutputSchema
from spectramr.data.writers.output_writer import OutputWriter
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.async_writer import CheckpointWriter, snapshot_to_cpu
from spectramr.infrastructure.training.snapshot.render import render_image_preview
from tests.unit.infrastructure.checkpointing.conftest import make_run_state
from torchvision.utils import save_image

WEIGHT_MIB = 32


def big_state(fmt: str, device: torch.device) -> dict:
    state = make_run_state(fmt)
    w = {f"w{i}": torch.randn(1024, 1024, device=device) for i in range(WEIGHT_MIB // 4)}
    state["models"]["generator"] = w
    state["ema"]["generator"] = {k: v.clone() for k, v in w.items()}
    return state


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    rec = Recorder("writers_real", device)
    scratch = RESULTS / "_scratch_writers"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    kw = {"warmup": args.warmup, "reps": args.reps, "on_cuda": False}

    for fmt, ext in (("pt", "pt"), ("safetensors", "safetensors")):
        state = big_state(fmt, device)
        moved = 2 * WEIGHT_MIB * 2**20
        tag = f"{fmt} {2 * WEIGHT_MIB} MiB"
        host = snapshot_to_cpu(state)
        rec.add(
            "ckpt on-step: snapshot_to_cpu",
            tag,
            bench(lambda: snapshot_to_cpu(state), bytes_moved=moved, **kw),
        )
        rec.add(
            "ckpt off-thread: codecs.write",
            tag,
            bench(lambda: codecs.write(scratch / f"a.{ext}", host), bytes_moved=moved, **kw),
        )
        rec.add(
            "ckpt sync total (device state)",
            tag,
            bench(lambda: codecs.write(scratch / f"b.{ext}", state), bytes_moved=moved, **kw),
        )
        writer = CheckpointWriter()
        stalls = []
        for i in range(args.warmup + args.reps):
            t0 = time.perf_counter_ns()
            writer.submit(scratch / f"c.{ext}", state, None)
            if i >= args.warmup:
                stalls.append((time.perf_counter_ns() - t0) / 1e6)
            writer.drain()
        writer.close()
        rec.add("ckpt CheckpointWriter.submit stall", tag, summarize(stalls))

    vol = torch.randn(1, 128, 128, 64)
    for fmt in ("nifti", "h5", "npy"):
        writer = OutputWriter(ModeOutputSchema(format=fmt), scratch / f"out_{fmt}")
        rec.add(
            f"OutputWriter.write {fmt}",
            "1x128x128x64",
            bench(
                lambda: writer.write(vol, subject_id="s", file_id="f"),
                bytes_moved=vol.numel() * 4,
                **kw,
            ),
        )

    k = torch.randn(4, 8, 256, 256, dtype=torch.complex64, device=device)
    preview = render_image_preview(k, in_kspace=True, authoritative=True)
    rec.add(
        "snapshot render_image_preview",
        "4x8x256x256",
        bench(
            lambda: render_image_preview(k, in_kspace=True, authoritative=True),
            on_cuda=device.type == "cuda",
            warmup=args.warmup,
            reps=args.reps,
        ),
    )
    rec.add(
        "snapshot save_image PNG",
        "4x1x256x256",
        bench(lambda: save_image(preview.float(), scratch / "p.png"), **kw),
    )
    shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
