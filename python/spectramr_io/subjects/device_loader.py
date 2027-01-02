"""``SubjectsLoader(dataset, device="cuda")``: whole batches transformed on the GPU.

The worker threads read and collate the untransformed subjects; the copy and the dataset's
transform then run on a side stream, ahead of the consumer (``DevicePrefetcher``). A batch holds
what the CPU loader's holds for the same seed, pass and indices, its tensors on the device.
Subjects whose shapes differ, or that a gate makes differ, go through the transform one by one and
are stacked afterwards, as the CPU loader does. The host waits for a batch's data checks before
serving it, so bad data raises with its own batch. Device memory: the batch served, ``AHEAD`` more,
and for the one in the transform its input and the working set.
"""

from __future__ import annotations

import functools
from collections import deque
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import torch

from spectramr_io import _native as native
from spectramr_io import dispatch
from spectramr_io.subjects import draws
from spectramr_io.subjects.batch_steps import has_batch_step
from spectramr_io.subjects.image import Image
from spectramr_io.subjects.image_names import MetadataHead, share_names
from spectramr_io.subjects.transform import Transform

#: Batches in flight.
AHEAD = 2

#: Per device, the side streams no pass is using. torch caches memory per stream, so a new stream
#: each pass would leave the last one's cache unused until the device is full.
_IDLE: dict[torch.device, list[Any]] = {}


def checked_device(device: Any, loader: Any) -> torch.device | None:
    """The CUDA device of a loader given ``device``; None for the CPU. What the device path does
    not serve raises here, before a pass starts."""
    from spectramr_io.subjects.loader import is_stock

    probe = torch.empty(0, device=device or "cpu")
    device = dispatch.device_of(probe, op="SubjectsLoader(device=...)")
    if not probe.is_cuda:
        return None
    dataset = loader.dataset
    if not is_stock(dataset):
        raise NotImplementedError(
            f"SubjectsLoader(device={str(device)!r}) runs the transform of a SubjectsDataset; "
            f"{type(dataset).__name__} makes its items on the CPU. Leave device out and wrap the "
            "loader in spectramr_io.DevicePrefetcher to copy its batches"
        )
    if loader.collate_fn is not type(loader)._collate:
        raise NotImplementedError("SubjectsLoader(device=...) takes no collate_fn of your own")
    if dataset._transform is not None and not isinstance(dataset._transform, Transform):
        raise NotImplementedError(
            f"{dataset._transform!r} is no spectramr_io transform, so it has no CUDA form"
        )
    return device


def _layout(subject: Mapping[str, Any]) -> tuple:
    """What two subjects must share to be one batch before their transform."""

    def one(v: Any) -> Any:
        data = v.data if isinstance(v, Image) else v
        return (tuple(data.shape), data.dtype) if isinstance(data, torch.Tensor) else type(v)

    return tuple((k, one(v)) for k, v in subject.items())


def _parts(subjects: list[Any], *, names: bool = False) -> list[dict[str, Any]]:
    """One collated batch when the subjects stack, else one per subject. ``names``: the chain holds
    a step that reads which names are one image, so those share a buffer."""
    groups = [subjects] if len({_layout(s) for s in subjects}) == 1 else [[s] for s in subjects]
    # Page-locked here, so the pass has nothing to copy a second time.
    parts = [native.plane_collate(g, pin=True) for g in groups]
    if names:
        for part, group in zip(parts, groups, strict=True):
            share_names(part, group)
    return parts


def _joined(values: list[Any], key: str) -> Any:
    """The batch of batches ``values``, as the host collate would have stacked their items."""
    first = values[0]
    if len(values) == 1:
        return first
    if isinstance(first, Mapping):
        return {k: _joined([v[k] for v in values], f"{key}.{k}") for k in first}
    if isinstance(first, torch.Tensor):
        if len({tuple(v.shape[1:]) for v in values}) > 1:
            raise RuntimeError(
                f"the subjects of a batch have {key!r} of shapes "
                f"{[tuple(v.shape[1:]) for v in values]} after the transform, so they do not "
                "stack; add a CropOrPad or a Resize, or use batch_size=1"
            )
        return torch.cat(values)
    if isinstance(first, np.ndarray):
        return np.concatenate(values)
    return [x for v in values for x in v]


class _Run:
    """The transform of one pass, run on each copied batch in the order of ``batches``."""

    def __init__(
        self, transform: Any, root: int | None, pass_index: int, batches: list, device: Any
    ) -> None:
        from spectramr_io.subjects.compose import Compose

        self.chain = Compose([] if transform is None else [transform])
        self.root, self.pass_index, self.batches = root, pass_index, iter(batches)
        self.device = device
        #: The data checks of the batches made and not yet served, oldest first. They cannot
        #: travel in a batch, which holds tensors and plain values only.
        self.checks: deque[Any] = deque()

    def __call__(self, moved: list[Any], host: list[Any]) -> dict[str, Any]:
        from spectramr_io import gpu_status
        from spectramr_io.gpu_chain import PlaneKey, chain_input, run_chain_parts

        samples, done = [str(i) for i in next(self.batches)], []
        groups = [samples] if len(host) == 1 else [[s] for s in samples]
        try:
            for part, source, group in zip(moved, host, groups, strict=True):
                key = PlaneKey(self.root, self.pass_index, group)
                done += run_chain_parts(self.chain, chain_input(part, source), key=key, host=source)
        finally:
            self.checks.append(gpu_status.take(self.device))
        keys = done[0].keys()  # as in the host collate, the first subject says which
        if any(keys - d.keys() for d in done):
            raise RuntimeError("the subjects of a batch have different entries after the transform")
        return {k: _joined([d[k] for d in done], k) for k in keys}


def batches(loader: Any) -> Iterator[dict[str, Any]]:
    """The next pass of ``loader`` on its device."""
    from spectramr_io import gpu
    from spectramr_io.prefetch import DevicePrefetcher
    from spectramr_io.subjects.loader import SubjectsDataset

    if loader.device_chain is not None:
        raise ValueError("a loader has a device_chain or a device=, not both")
    gpu.init()
    dataset = loader.dataset
    names = has_batch_step(dataset._transform)
    # An empty head hands the items on over the storages their names share.
    head = MetadataHead([]) if names else None
    raw = SubjectsDataset(dataset._subjects, head, load_getitem=dataset.load_getitem)
    collate = functools.partial(_parts, names=names)
    live, pass_index, seed = loader._open_pass(raw, collate, pin=True, slots=False)
    root = draws.plan_root() if seed is None else seed
    run = _Run(dataset._transform, root, pass_index, loader._plane_batches, loader.device)
    idle = _IDLE.setdefault(loader.device, [])
    side = idle.pop() if idle else torch.cuda.Stream(loader.device)
    feed = iter(
        DevicePrefetcher(
            live, loader.device, depth=AHEAD, stream=side, on_device=run, background=True
        )
    )
    try:
        for batch in feed:
            run.checks.popleft().check()
            yield batch
            del batch  # not held while the next ones are made
    finally:
        feed.close()
        idle.append(side)
