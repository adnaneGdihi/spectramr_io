"""A transform called on a ``Subject``, an ``Image`` or a tensor whose data is on a CUDA device.

The call runs there as a batch of one (``gpu_chain.run_chain``) and returns what the CPU call
returns, with its data on the device: the draws are the host's, the values agree within each
stage's device bound. It waits for the stages' data checks, so bad data raises as it does on the
CPU; ``SubjectsLoader(device=...)`` runs whole batches and overlaps them instead. A step with no
CUDA form (a ``Lambda``, a Python transform) raises by name: nothing moves to the CPU unasked.
The drawn parameters stay on the device path, so the result's history cannot be replayed.
"""

from __future__ import annotations

import copy
from typing import Any

import torch

from spectramr_io import _native as native
from spectramr_io.subjects import draws
from spectramr_io.subjects.image import Image, LabelMap, ScalarImage
from spectramr_io.subjects.subject import DEVICE_STEP, Subject


def _loaded(image: Image) -> Any:
    """``image``'s tensor if it is in memory; a lazy image is not read."""
    return dict.get(image, "data")


def cuda_device(data: Any) -> torch.device | None:
    """The CUDA device ``data``'s images are on; None when they are on the host."""
    if isinstance(data, torch.Tensor):
        return data.device if data.is_cuda else None
    if isinstance(data, Image):
        return cuda_device(_loaded(data))
    if not isinstance(data, Subject):
        return None
    found = {cuda_device(_loaded(v)) for v in dict.values(data) if isinstance(v, Image)}
    if found <= {None}:
        return None
    if len(found) > 1:
        raise ValueError(
            f"the subject's images are on {sorted(str(d or 'cpu') for d in found)}; move them to "
            "one device (subject.to(device))"
        )
    return found.pop()


def _batch(subject: Subject, device: torch.device) -> dict[str, Any]:
    """``subject`` as the host collate lays out a batch of one, each image's data on ``device``."""
    from spectramr_io.gpu_chain import stays_on_host

    out: dict[str, Any] = {}
    for key, v in subject.items():
        if isinstance(v, Image):
            # The collate reads CPU memory, so it sees a placeholder for the data.
            data = v.data  # first: it reads a lazy image, affine included
            entry = native.plane_collate([{key: {**dict(v), "data": torch.zeros(1)}}])[key]
            out[key] = {**entry, "data": data[None].contiguous()}
        elif isinstance(v, torch.Tensor) and not stays_on_host(key):
            out[key] = v.to(device)[None]
        else:
            host = v.cpu() if isinstance(v, torch.Tensor) else v
            out[key] = native.plane_collate([{key: host}])[key]
    return out


def _subject(source: Subject, before: dict[str, Any], after: Any, own: bool) -> Subject:
    """The subject of the one item of ``after``, keeping ``source``'s classes and fields."""
    items: dict[str, Any] = {}
    for key, v in after.items():
        old, prev = source.get(key), before.get(key)
        if isinstance(v, dict) and "data" in v:
            data, affine = v["data"][0], v["affine"][0]
            # An image a stage added may be a view of an input.
            if own and (prev is None or data.data_ptr() == prev["data"].data_ptr()):
                data = data.clone()
            if isinstance(old, Image):
                image = copy.copy(old)
                image.set_data(data)
                image.affine = affine
            else:
                made = LabelMap if v["type"][0] == "label" else ScalarImage
                image = made(tensor=data, affine=affine)
            items[key] = image
        else:
            items[key] = old if v is prev else v[0]
    new = type(source)(items)
    new.applied_transforms = [*source.applied_transforms, (DEVICE_STEP, {})]
    new._plane_draws = after.draws[0]
    return new


def call(transform: Any, data: Any, device: torch.device) -> Any:
    """``transform(data)`` on ``device``, which holds ``data``."""
    from spectramr_io import gpu_status
    from spectramr_io.gpu_chain import PlaneKey, run_chain
    from spectramr_io.subjects.compose import Compose

    subject = data
    if not isinstance(data, Subject):
        subject = Subject(image=data if isinstance(data, Image) else ScalarImage(tensor=data))
    root, pass_index, sample = draws.stage_key() or (None, 0, "")
    batch = _batch(subject, device)
    key = PlaneKey(root, pass_index, [sample], [int(subject._plane_draws)])
    tensors = {k: v for k, v in subject.items() if isinstance(v, torch.Tensor)}
    host = {k: v[None] for k, v in tensors.items() if not v.is_cuda}
    with torch.cuda.device(device):
        try:
            done = run_chain(Compose([transform]), batch, key=key, host=host)
        finally:
            checks = gpu_status.take(device)
    checks.check()
    out = _subject(subject, batch, done, bool(transform.copy))
    if subject is data:
        return out
    return out["image"] if isinstance(data, Image) else out["image"].data
