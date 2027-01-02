"""``SubjectsLoader(dataset, device="cuda")``: whole batches transformed on the GPU.

The worker threads read and collate the untransformed subjects; the copy and the dataset's
transform then run on a side stream, ahead of the consumer (``DevicePrefetcher``). A batch holds
what the CPU loader's holds for the same seed, pass and indices, its tensors on the device.
Subjects whose shapes differ, or that a gate makes differ, go through the transform one by one and
are stacked afterwards, as the CPU loader does. Device memory: ``AHEAD`` batches and the working
set of one transform.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import torch

from spectramr_io import _native as native
from spectramr_io.subjects import draws
from spectramr_io.subjects.image import Image
from spectramr_io.subjects.transform import Transform

#: Batches in flight.
AHEAD = 2


def checked_device(device: Any, loader: Any) -> torch.device | None:
    """The CUDA device of a loader given ``device``; None for the CPU. What the device path does
    not serve raises here, before a pass starts."""
    from spectramr_io.subjects.loader import SubjectsDataset

    if device is None or (device := torch.device(device)).type == "cpu":
        return None
    if device.type != "cuda":
        raise ValueError(f"SubjectsLoader(device={str(device)!r}): only CUDA devices and the CPU")
    dataset = loader.dataset
    if type(dataset) is not SubjectsDataset:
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


def _parts(subjects: list[Any]) -> dict[str, Any]:
    """One collated batch when the subjects stack, else one per subject."""
    if len({_layout(s) for s in subjects}) == 1:
        return {"parts": [native.plane_collate(subjects)]}
    return {"parts": [native.plane_collate([s]) for s in subjects]}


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

    def __init__(self, transform: Any, root: int | None, pass_index: int, batches: list) -> None:
        from spectramr_io.subjects.compose import Compose

        self.chain = None if transform is None else Compose([transform])
        self.root, self.pass_index, self.batches = root, pass_index, iter(batches)
        #: The data checks of the batches made and not yet served, oldest first.
        self.checks: deque[Any] = deque()

    def __call__(self, moved: Mapping[str, Any], host: Mapping[str, Any]) -> dict[str, Any]:
        from spectramr_io import gpu_status
        from spectramr_io.gpu_chain import chain_input

        samples, done, at = [str(i) for i in next(self.batches)], [], 0
        pairs = list(zip(moved["parts"], host["parts"], strict=True))
        size = len(samples) // len(pairs)
        device = torch.cuda.current_device()
        try:
            for part, source in pairs:
                done += self._run(chain_input(part, source), samples[at : at + size])
                at += size
        finally:
            self.checks.append(gpu_status.take(device))
        keys = done[0].keys()
        if any(d.keys() != keys for d in done):
            raise RuntimeError("the subjects of a batch have different entries after the transform")
        return {k: _joined([d[k] for d in done], k) for k in keys}

    def _run(self, batch: dict[str, Any], samples: list[str]) -> list[dict[str, Any]]:
        from spectramr_io.gpu_chain import PlaneKey, UnevenBatchError, _rows, run_chain

        if self.chain is None:
            return [batch]
        key = PlaneKey(self.root or 0, self.pass_index, samples)
        try:
            out = run_chain(self.chain, batch, key=key)
        except UnevenBatchError:
            if len(samples) == 1:
                raise
            return [
                one
                for i, s in enumerate(samples)
                for one in self._run({k: _rows(v, [i], len(samples), {}) for k, v in batch.items()}, [s])
            ]  # fmt: skip
        if self.root is None and any(out.draws):
            raise RuntimeError(draws.NO_SEED.format(self.chain.transforms[0].name))
        return [dict(out)]


def batches(loader: Any, device: torch.device) -> Iterator[dict[str, Any]]:
    """The next pass of ``loader`` on ``device``."""
    from spectramr_io import gpu
    from spectramr_io.prefetch import DevicePrefetcher
    from spectramr_io.subjects.loader import SubjectsDataset

    gpu.init()
    dataset = loader.dataset
    raw = SubjectsDataset(dataset._subjects, load_getitem=dataset.load_getitem)
    live, pass_index, seed = loader._open_pass(raw, _parts, pin=True, slots=False)
    root = draws.plan_root() if seed is None else seed
    run = _Run(dataset._transform, root, pass_index, loader._plane_batches)
    for batch in DevicePrefetcher(live, device, depth=AHEAD, on_device=run):
        run.checks.popleft().check()
        yield batch
