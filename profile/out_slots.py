"""One loader pass with a Python collate: collate then ``pin_batch`` against ``out_slots``.

    python profile/out_slots.py                 # CUDA node: pinned, the case out_slots is for
    python profile/out_slots.py --device cpu    # pageable slab: the cost of the layout call only

The collate is ``spectramr.data.plane.collation.ImageCollateStrategy`` (``layout`` + ``out=``),
called through a two-line adapter. Each variant is the wall time of a whole
``plane_item_pass`` over ``BATCHES`` batches on one worker thread, after ``--warmup`` passes;
median of ``--reps``. On CUDA each batch is also moved with ``transfer.to_device`` and the copy
is timed. Every variant's batches are checked bitwise against the first variant's before any time
is printed.
"""

import torch
from _harness import Recorder, bench, parse_args, pin_one_thread, resolve_device
from spectramr.data.plane.collation import ImageCollateStrategy
from spectramr_io import plane_item_pass, transfer

N, BATCHES = 8, 16
SHAPE = (2, 320, 320)  # a complex64 2-coil slice pair: 1.6 MiB per key per sample


class _Collate:
    def __init__(self) -> None:
        self.s = ImageCollateStrategy()

    def __call__(self, samples, out=None):
        return self.s.collate(samples, out)

    def layout(self, samples):
        return self.s.layout(samples)


class _Items(torch.utils.data.Dataset):
    def __init__(self) -> None:
        g = torch.Generator().manual_seed(0)
        self.x = [torch.randn(SHAPE, generator=g, dtype=torch.complex64) for _ in range(N * 2)]

    def __len__(self) -> int:
        return N * BATCHES

    def __getitem__(self, i):
        x = self.x[i % len(self.x)]
        return {"input": x, "target": x * 2}


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    pin_one_thread()
    rec = Recorder("out_slots", device)
    ds, collate = _Items(), _Collate()
    batches = [list(range(k * N, (k + 1) * N)) for k in range(BATCHES)]
    pin = device.type == "cuda"
    nbytes = BATCHES * N * 2 * ds.x[0].numel() * 8
    tag = f"{BATCHES}x{N}x{'x'.join(map(str, SHAPE))} pin={pin}"

    def run(out_slots):
        return list(
            plane_item_pass(
                ds, False, batches, 0, 1, None, 0, 2, collate, None, pin, None, out_slots
            )
        )

    ref = run(False)
    for out_slots in (False, True):
        got = run(out_slots)
        for g, r in zip(got, ref, strict=True):
            assert all(torch.equal(g[k], r[k]) for k in r), "out_slots changed the batch"
    kw = {"warmup": args.warmup, "reps": args.reps, "bytes_moved": nbytes}
    for out_slots in (False, True):
        name = "out_slots (one write)" if out_slots else "collate + pin_batch" if pin else "collate"
        rec.add(f"pass: {name}", tag, bench(lambda o=out_slots: run(o), on_cuda=False, **kw))
    if not pin:
        return
    for out_slots in (False, True):
        held = run(out_slots)
        moved = sum(len(transfer.device_storages(b)) for b in held)
        name = f"H2D: {'out_slots' if out_slots else 'pin_batch'} ({moved} copies)"

        def h2d(held=held):
            for b in held:
                transfer.to_device(b, device)

        rec.add(name, tag, bench(h2d, on_cuda=True, **kw))


if __name__ == "__main__":
    main()
