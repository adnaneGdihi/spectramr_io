"""The real M4Raw slice-record loader on a synthetic phantom: per item, collate, and epoch.

Built from the project's own classes (M4RawRepetitionDataset + ComplementaryRepMasking +
TorchIOQueueBuilder), not stand-ins, so Scalene on this scenario points at real code. The
phantom is 64x64, so absolute ms are small; the *split between stages* is the result.
Host-only: the device flag is accepted for a uniform CLI.
"""

import itertools
import shutil

from _harness import RESULTS, Recorder, bench, parse_args, resolve_device
from spectramr.data.builders.torchio_queue_builder import TorchIOQueueBuilder, TorchIOQueueConfig
from spectramr.data.datasets.m4raw_dataset import M4RawRepetitionDataset
from spectramr.data.transforms.complementary_rep_masking import ComplementaryRepMasking
from tests.fixtures import m4raw_slice_volumes as vols
from torch.utils.data import DataLoader

BATCH = 4


def build(root):
    files = []
    for g, patient in enumerate(("2022061001", "2022061002")):
        files += vols.write_group(root / "data", patient, seed=g + 1)
    vols.write_maps(root / "maps", files)
    mask = ComplementaryRepMasking(
        acceleration=4.0, center_fraction=0.08, mode="full_target", pattern="poisson_disk"
    )
    return M4RawRepetitionDataset(
        files,
        transform=mask,
        single_contrast=True,
        coil_processing_mode="none",
        coil_maps_root=root / "maps",
        coil_maps_missing="raise",
        slice_level_records=True,
        target_mode="phase_aligned_mean",
        nex_target_exclude_input=True,
        emit_alternate_input=True,
    )


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    rec = Recorder("loader_m4raw", device)
    root = RESULTS / "_scratch_loader"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    ds = build(root)
    n = len(ds)
    batches = max(1, min(6, n // BATCH))
    tag = f"{n} items, bs={BATCH}"
    kw = {"warmup": args.warmup, "reps": args.reps, "on_cuda": False}

    idx = itertools.cycle(range(n))
    rec.add("dataset[i] (per item)", tag, bench(lambda: ds[next(idx)], items=1, **kw))

    config = TorchIOQueueConfig(
        queue_length=4,
        samples_per_volume=1,
        patch_size=(vols.HEIGHT, vols.WIDTH, 1),
        batch_size=BATCH,
        dataset_type="m4raw",
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
    )
    _, queue_loader = TorchIOQueueBuilder.build_train_queue(ds, config)
    collate = queue_loader.collate_fn
    items = [ds[i] for i in range(BATCH)]
    rec.add("collate (queue collate_fn)", tag, bench(lambda: collate(items), items=BATCH, **kw))

    def epoch(loader):
        return lambda: list(itertools.islice(loader, batches))

    for workers in (0,) if args.inprocess else (0, 2):
        plain = DataLoader(
            ds,
            batch_size=BATCH,
            shuffle=True,
            num_workers=workers,
            persistent_workers=workers > 0,
            collate_fn=collate,
        )
        rec.add(
            f"plain loader, {workers} workers",
            tag,
            bench(epoch(plain), items=batches * BATCH, **kw),
        )
    if not args.inprocess:
        rec.add(
            "torchio queue loader", tag, bench(epoch(queue_loader), items=batches * BATCH, **kw)
        )
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
