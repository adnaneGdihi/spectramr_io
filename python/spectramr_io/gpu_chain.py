"""Chains on a device batch (``--features cuda`` wheel): the compound degradation chain
(:func:`degrade_chain`) and a plane ``Compose`` tree (:func:`run_chain`).

``degrade_chain`` is the device sibling of ``DegradationChain.apply_into``: ``links`` are the
``(axis, theta)`` pairs of a chain (each optionally with its axis kwargs), validated here by the host :class:`~spectramr_io.degradation_chain.DegradationChain` (axis,
theta and ``requirements`` checks) before anything is enqueued, each link is seeded as ``degrade_into`` seeds it, the batch stays on the
device between links, a real input is lifted once and ``|y|`` is written once, at the end. torch
owns every buffer and the stream, as in :mod:`spectramr_io.gpu`; nothing waits for the host.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io import _native, dispatch, gpu, gpu_stage, gpu_status
from spectramr_io.degradation_chain import ChainLink, DegradationChain
from spectramr_io.hooks import NO_SEED

_REG = "physics_registry"


def degrade_chain(
    links: Sequence[tuple[str, float] | tuple[str, float, Mapping[str, Any]]],
    x: Any,
    master_seed: int,
    *,
    inputs: Mapping[str, Any] | None = None,
    requirements: Iterable[str] = (),
    out: Any | None = None,
) -> Any:
    """The chain ``links`` on the CUDA batch ``x`` ``(B, C, H, W)`` (complex64 or float32).

    Returns the float32 magnitude ``out`` (allocated when not given; it must not overlap ``x``).
    ``inputs`` are shared by the links that declare them, as ``DegradationChain.apply_into``'s.
    ``requirements`` names the inputs the caller will pass, as for ``DegradationChain``.
    Enqueued on ``x``'s device's current stream.
    """
    import torch

    chain = DegradationChain(
        [ChainLink(str(k[0]), float(k[1]), dict(k[2]) if len(k) > 2 else {}) for k in links],
        requirements,
    )
    gpu.init()
    xb = gpu._as_batch(x, "x")
    if out is None:
        out = torch.empty(xb.shape, dtype=torch.float32, device=xb.device)
    ob = gpu._as_batch(out, "out")
    if ob.shape != xb.shape or ob.dtype != torch.float32 or ob.device != xb.device:
        raise ValueError("out must be float32 with x's shape and device")
    dispatch.refuse_flagged(ob, "degrade_chain")
    lo, hi = xb.data_ptr(), xb.data_ptr() + xb.numel() * xb.element_size()
    if ob.data_ptr() < hi and lo < ob.data_ptr() + ob.numel() * ob.element_size():
        raise ValueError("out overlaps x; the chain writes out while it reads x")
    pairs = [link.as_tuple() for link in chain.links]
    dev, dtype, shape = xb.device.index, str(xb.dtype).removeprefix("torch."), list(xb.shape)
    inp = dict(inputs) if inputs else None
    nbytes = _native.gpu_degrade_chain_workspace(pairs, shape, dtype, dev, master_seed, inp)
    ws = torch.empty(nbytes, dtype=torch.uint8, device=xb.device)
    stream = dispatch.frame(xb.device)[1]
    status, rec = None, None
    reporting = sorted({a for a, *_ in pairs if _native.gpu_degrade_reasons(_REG, a)})
    if len(reporting) > 1:
        raise NotImplementedError(f"a chain with two status-reporting axes {reporting}")
    if reporting:
        status = torch.empty(shape[0], dtype=torch.int32, device=xb.device)
        rec = gpu_status.reserve(f"{_REG}/{reporting[0]}", (), xb.device)
    _native.gpu_degrade_chain(
        pairs,
        dev,
        stream,
        dispatch.resolved(xb),
        ob,
        shape,
        dtype,
        master_seed,
        ws,
        inp,
        status,
        rec,
    )
    if status is not None:
        gpu_status.landed(xb.device)
    return out


class UnevenBatchError(NotImplementedError, ValueError):
    """A gate passed some items only and the stage changed their shape or entries. One tensor per
    image cannot hold such a batch: run its items apart (:func:`run_chain_parts`) or on the host."""


@dataclass(frozen=True)
class PlaneKey:
    """What the draws of a plane chain are keyed by: the root seed, the pass, each item's sample
    (as ``draw_scope`` takes them) and each item's draw counter (0 when not given). A chain that
    draws raises when ``root`` is None."""

    root: int | None
    pass_index: int
    samples: Sequence[Any]
    counters: Sequence[int] | None = None


class ChainBatch(dict):
    """A batch after :func:`run_chain`; ``draws`` holds each item's draw counter."""

    draws: list[int]


def stays_on_host(key: str) -> bool:
    """Whether a stage reads the batch entry ``key`` on the host."""
    return key in gpu_stage._META_KEYS or key.startswith("_")


def chain_input(moved: Mapping[str, Any], host: Mapping[str, Any]) -> dict[str, Any]:
    """``moved`` (``to_device(host, ...)``) with what a chain reads on the host taken from
    ``host``: each image's affine, the items' standing meta (``file_id``, ``slice_index``) and the
    private stamps a stage consumes (a leading underscore)."""
    out = {k: host[k] if stays_on_host(k) else v for k, v in moved.items()}
    for key, v in moved.items():
        if gpu_stage._is_image(v):
            out[key] = {**v, "affine": host[key].get("affine")}
    return out


def _buffer(t: Any) -> tuple:
    return t.data_ptr(), t.shape, t.stride(), t.dtype


#: The fields every image dict has.
_FIELDS = {"data", "affine", "type", "path", "stem"}


def _described(batch: Mapping[str, Any]) -> list[tuple]:
    """Each image for ``ChainCursor.next``. One with entries of its own (a ``<key>.mask``, a
    field a stage added) counts as a buffer of its own, since a stage may read them."""
    out: list[tuple] = []
    owners = {k.partition(".")[0] for k in batch if "." in k}
    buffers: dict[tuple, int] = {}
    for key, v in batch.items():
        if gpu_stage._is_image(v):
            for field in ("type", "affine"):
                if v.get(field) is None:
                    raise ValueError(f"batch[{key!r}] has no {field!r}; a chain needs each image's")
            if getattr(v["affine"], "is_cuda", False):
                raise ValueError(
                    f"batch[{key!r}]['affine'] is on the device, where the input or the last stage "
                    "put it; a chain reads affines on the host"
                )
            affines = v["affine"].reshape(-1, 16).tolist()
            alone = key in owners or not set(v) <= _FIELDS
            one = buffers.setdefault((key,) if alone else _buffer(v["data"]), len(buffers))
            out.append((key, list(v["data"].shape), list(v["type"]), affines, one))
    return out


def _rows(v: Any, rows: list[int], b: int, made: dict) -> Any:
    """Items ``rows`` of the batch value ``v``; no index is sent to the device. ``made`` keeps
    the tensor of a buffer already taken, so images that share one still do."""
    import torch

    if isinstance(v, Mapping):
        return {k: _rows(x, rows, b, made) for k, x in v.items()}
    if isinstance(v, torch.Tensor) and v.dim() and v.shape[0] == b:
        if rows == list(range(rows[0], rows[-1] + 1)):
            return v[rows[0] : rows[-1] + 1]
        if _buffer(v) not in made:
            made[_buffer(v)] = torch.stack([v[r] for r in rows])
        return made[_buffer(v)]
    if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == b:
        return v[rows]
    if isinstance(v, (list, tuple)) and len(v) == b:
        return [v[r] for r in rows]
    return v


def _merged(name: str, key: str, old: Any, new: Any, rows: list[int], made: dict) -> Any:
    """``old`` with items ``rows`` replaced by ``new``'s."""
    import torch

    if isinstance(old, Mapping):
        if set(old) != set(new):
            raise UnevenBatchError(_UNEVEN.format(name, f"fields of {key!r}"))
        return {k: _merged(name, f"{key}.{k}", x, new[k], rows, made) for k, x in old.items()}
    at = {r: i for i, r in enumerate(rows)}
    if isinstance(old, (torch.Tensor, np.ndarray)):
        if old.shape[1:] != new.shape[1:] or old.dtype != new.dtype:
            raise UnevenBatchError(_UNEVEN.format(name, f"shape or dtype of {key!r}"))
        items = [new[at[r]] if r in at else old[r] for r in range(old.shape[0])]
        if isinstance(old, np.ndarray):
            return np.stack(items)
        pair = (_buffer(old), _buffer(new))
        if pair not in made:
            made[pair] = torch.stack(items)
        return made[pair]
    if isinstance(old, (list, tuple)):
        return [new[at[r]] if r in at else v for r, v in enumerate(old)]
    if old != new:
        raise UnevenBatchError(_UNEVEN.format(name, f"value of {key!r}"))
    return old


_UNEVEN = (
    "{}: a gate passed only some items of the batch, and the stage changed the {}; the items no "
    "longer form one batch"
)


#: Stages the host computes in float32 whatever a real image's dtype, float64 apart: a device
#: call on a lifted image gives the host's output, dtype included.
_FLOAT32_WORK = {"Affine", "ElasticDeformation", "RandomElasticDeformation"}


#: Whole-batch stages that read their grid off one image, by default ``input``. Every image has
#: that grid, or the stage refuses the batch, so a batch without an ``input`` names its first.
_ANY_IMAGE = {"CropOrPad"}


def _lifted(name: str, v: Any, options: Any) -> tuple[Any, Any]:
    """``v``, an image, as the float32 the device stage ``name`` reads, and the dtype its output goes
    back to (None: it stays)."""
    import torch

    x = v["data"]
    narrow = x.dtype in (torch.uint8, torch.int8, torch.int16)
    if name in _FLOAT32_WORK:
        whole = not x.is_floating_point()
        border = any(o.get("default_pad_value") in ("mean", "otsu") for o in options)
        # A border statistic of integers is taken in float64, which the lifted image loses.
        if x.is_complex() or x.dtype in (torch.float32, torch.float64) or (whole and border):
            return v, None
        return {**v, "data": x.to(torch.float32)}, None
    if name == "RandomAnisotropy" and narrow and set(v["type"]) == {"label"}:
        return {**v, "data": x.to(torch.float32)}, x.dtype  # nearest: every value comes back exact
    return v, None


def _each(
    name: str, batch: dict[str, Any], calls: list[tuple], rows: list[int]
) -> dict[str, Any]:
    """The device calls of one stage on the items ``rows`` of the chain's batch."""
    for image, options, seeds in calls:
        kw, back = {}, None
        if image is not None:
            kw = {"image": image}
            lifted, back = _lifted(name, batch[image], options)
            batch = {**batch, image: lifted}
        elif name in _ANY_IMAGE and "input" not in batch:
            kw = {"image": next(k for k, v in batch.items() if gpu_stage._is_image(v))}
        batch = dict(gpu_stage.stage(name, batch, options, seeds=seeds, rows=rows, **kw))
        if back is not None:
            batch[image] = {**batch[image], "data": batch[image]["data"].to(back)}
    return batch


#: Stages that plan from the values of images they only read, on the host.
_HOST_MAPS = {"Degrade"}


def _host_maps(
    name: str,
    calls: list[tuple],
    rows: list[int],
    now: Mapping[str, Any],
    start: Mapping[str, Any],
    host: Mapping[str, Any] | None,
) -> list[tuple]:
    """``calls`` with the voxels of each image a stage reads, from ``host``: the batch's copy
    there stands for the device's only while no stage has written the image (``start``)."""
    if name not in _HOST_MAPS or not calls or not calls[0][1][0]["images"]:
        return calls
    keys = list(calls[0][1][0]["images"].values())
    for key in keys:
        if key not in now:
            raise KeyError(f"{name}: an input is read from image {key!r}, not in the batch")
        if host is None or key not in host or now[key]["data"] is not start.get(key):
            raise NotImplementedError(
                f"{name} plans from the values of image {key!r} on the host, and the device's are "
                "not copied back: the image must come through SubjectsLoader(device=...) with no "
                "transform changing it first. Otherwise give its values as an array in inputs"
            )
    voxels = [[host[key]["data"][r] for key in keys] for r in rows]
    return [
        (image, [{**o, "image_arrays": v} for o, v in zip(options, voxels, strict=True)], seeds)
        for image, options, seeds in calls
    ]


def _publish(
    batch: dict[str, Any],
    before: Mapping[str, Any],
    published: list[tuple[list, dict[str, Any]]],
    dev: Any,
) -> None:
    """The stage's host metadata: images' affines, and its entries collated as the host collate
    does, tensors on the device as the rest of a moved batch."""
    import torch

    for column in zip(*(affines for affines, _ in published), strict=True):
        key = column[0][0]
        affine = np.array([a for _, a in column], dtype=np.float64)
        # An array or a tensor, as the batch's collate made it (a new image has none yet).
        old = before[key] if key in before else next(filter(gpu_stage._is_image, before.values()))
        like = isinstance(old["affine"], torch.Tensor)
        batch[key] = {**batch[key], "affine": torch.tensor(affine) if like else affine}
    for key in published[0][1]:
        v = _native.plane_collate([{key: entries[key]} for _, entries in published])[key]
        if isinstance(v, torch.Tensor):
            v = v.pin_memory().to(dev, non_blocking=True)
        batch[key] = v


def run_chain(
    chain: Any,
    batch: Mapping[str, Any],
    *,
    key: PlaneKey,
    on_stage: Callable[[str, dict[str, Any]], None] | None = None,
    host: Mapping[str, Any] | None = None,
) -> ChainBatch:
    """The plane chain ``chain`` (a ``Compose`` tree) on a collated batch of CUDA tensors.

    An image is the collate's dict: ``data`` on the device, ``affine`` ``(B, 4, 4)`` and ``type``
    on the host. The outputs equal the host chain's on the same items, within each stage's device
    bound: gates, ``OneOf`` choices and draws come from the host's streams (``ChainCursor``), and
    a gate that splits the batch runs the stage on the items it passed. The applied-transforms
    history is not kept. Images over one buffer run once where the stage treats them alike, and
    share the output; no device stage writes into its input. ``on_stage(name, batch)`` sees the
    batch after each stage. A step with no device form raises by name before anything is
    enqueued; a Python step with ``_plane_keeps`` raises when it would change an item. A step with
    ``apply_device_batch`` runs that (``subjects/batch_steps.py``), and the stages on each side of it
    are checked when their turn comes. Work goes to the device's current stream; nothing waits for
    it, so data checks surface in
    ``gpu.check()``, or in the batch's own ``gpu.take()``. A batch the device cannot hold as one
    tensor per image raises :class:`UnevenBatchError`. ``host`` is the batch before its copy to
    the device, for a stage that plans from an image's values.
    """
    from spectramr_io.subjects.batch_steps import has_batch_step, run_with_batch_steps

    gpu.init()
    if has_batch_step(chain):
        return run_with_batch_steps(chain, batch, key=key, on_stage=on_stage)
    samples = [str(s) for s in key.samples]
    b = len(samples)
    counters = [0] * b if key.counters is None else [int(k) for k in key.counters]
    root = 0 if key.root is None else int(key.root)
    cursor = _native.ChainCursor(chain, root, int(key.pass_index), samples, counters)
    start = {k: v["data"] for k, v in batch.items() if gpu_stage._is_image(v)}
    if not start:
        raise ValueError("run_chain: the batch holds no image dict with CUDA data")
    dev, single = next(iter(start.values())).device, set(_native.gpu_transform_ops())
    out: dict[str, Any] = dict(batch)
    while (step := cursor.next(_described(out))) is not None:
        name, rows, calls, published, once = step
        if key.root is None and cursor.counters != counters:
            raise RuntimeError(NO_SEED.format(name))
        if calls and calls[0][0] is None and name in single:
            raise NotImplementedError(f"{name} runs per image, and its plan names none")
        calls = _host_maps(name, calls, rows, out, start, host)
        whole, taken = len(rows) == b, {}
        part = out if whole else {k: _rows(v, rows, b, taken) for k, v in out.items()}
        served = {twin: kept for kept, twins in once for twin in twins}
        done = _each(name, {k: v for k, v in part.items() if k not in served}, calls, rows)
        for twin, kept in served.items():
            done[twin] = {
                **done[kept],
                **{k: part[twin][k] for k in ("path", "stem") if k in part[twin]},
            }
        done = {k: done[k] for k in [*(k for k in part if k in done), *done]}
        _publish(done, part, published, dev)
        if not whole:
            if set(done) != set(out):
                raise UnevenBatchError(_UNEVEN.format(name, "keys"))
            merged: dict = {}
            done = {
                k: v if done[k] is part[k] else _merged(name, k, v, done[k], rows, merged)
                for k, v in out.items()
            }
        out = done
        if on_stage is not None:
            on_stage(name, out)
    if key.root is None and cursor.counters != counters:  # gates that passed no item
        raise RuntimeError(NO_SEED.format(chain.name))
    result = ChainBatch(out)
    result.draws = cursor.counters
    return result


def run_chain_parts(
    chain: Any,
    batch: Mapping[str, Any],
    *,
    key: PlaneKey,
    host: Mapping[str, Any] | None = None,
) -> list[ChainBatch]:
    """:func:`run_chain` as one batch, or as a batch of one per item when its items end up unlike."""
    try:
        return [run_chain(chain, batch, key=key, host=host)]
    except UnevenBatchError:
        b = len(key.samples)
        if b == 1:
            raise
    counters = key.counters or [0] * b
    return [
        run_chain(
            chain,
            {k: _rows(v, [i], b, {}) for k, v in batch.items()},
            key=PlaneKey(key.root, key.pass_index, [key.samples[i]], [counters[i]]),
            host=host and {k: _rows(v, [i], b, {}) for k, v in host.items()},
        )
        for i in range(b)
    ]
