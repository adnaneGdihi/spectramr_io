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

from spectramr_io import _native, dispatch, gpu, gpu_stage, gpu_status
from spectramr_io.batch_rows import (
    UNEVEN,
    UnevenBatchError,
    as_held,
    buffer_of,
    merged,
    publish,
    rows_of,
)
from spectramr_io.degradation_chain import ChainLink, DegradationChain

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
            one = buffers.setdefault((key,) if alone else buffer_of(v["data"]), len(buffers))
            out.append((key, list(v["data"].shape), list(v["type"]), affines, one))
    return out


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


def _each(name: str, batch: dict[str, Any], calls: list[tuple], rows: list[int]) -> dict[str, Any]:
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
    host: Mapping[str, Any],
) -> list[tuple]:
    """``calls`` with the voxels of each image a stage reads, from ``host``: the batch's copy
    there stands for the device's only while no stage has written the image (``start``)."""
    if name not in _HOST_MAPS or not calls or not calls[0][1][0]["images"]:
        return calls
    keys = list(calls[0][1][0]["images"].values())
    for key in keys:
        if key not in now:
            raise KeyError(f"{name}: an input is read from image {key!r}, not in the batch")
        if key not in host or now[key]["data"] is not start.get(key):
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


def _torch_step(step: Any, batch: Mapping[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    """``step.apply_device_batch``, its affines in the form the batch holds them in."""
    done = dict(step.apply_device_batch(batch, source))
    for key, v in done.items():
        if isinstance(v, Mapping) and "affine" in v and v is not batch.get(key):
            done[key] = {**v, "affine": as_held(v["affine"], key, batch)}
    return done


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
    ``apply_device_batch`` runs that (``subjects/batch_steps.py``); ``host`` is the batch before its
    copy to the device, whose stamps such a step, and whose images a stage that plans from their
    values, read without waiting. Work goes to the device's
    current stream; nothing waits for it, so data checks surface in ``gpu.check()``, or in the
    batch's own ``gpu.take()``. A batch the device cannot hold as one tensor per image raises
    :class:`UnevenBatchError`.
    """
    gpu.init()
    require_cuda(batch)
    return walk(chain, batch, key=key, on_stage=on_stage, host=host)


def require_cuda(batch: Mapping[str, Any]) -> None:
    """Refuse a batch without an image on CUDA: a planned stage would find nothing to do in it."""
    if not any(map(gpu_stage._is_image, batch.values())):
        raise ValueError("run_chain: the batch holds no image dict with CUDA data")


def walk(
    chain: Any,
    batch: Mapping[str, Any],
    *,
    key: PlaneKey,
    on_stage: Callable[[str, dict[str, Any]], None] | None = None,
    source: Mapping[str, Any] | None = None,
    host: Mapping[str, Any] | None = None,
) -> ChainBatch:
    """The loop of :func:`run_chain`. ``source`` is ``run_with_batch_steps``'s; without one the names
    that are one image are read before the first torch step."""
    from spectramr_io.subjects.batch_steps import refuse_keep, untouched

    refuse_keep(chain)
    samples = [str(s) for s in key.samples]
    b = len(samples)
    counters = [0] * b if key.counters is None else [int(k) for k in key.counters]
    root = None if key.root is None else int(key.root)
    cursor = _native.ChainCursor(chain, root, int(key.pass_index), samples, counters)
    out: dict[str, Any] = dict(batch)
    given = (host or {}) if source is None else source
    # The host's value of an entry, good while the batch holds the one it was copied to.
    hosted = {
        k: (batch[k], v) for k, v in given.items() if k in batch and not isinstance(v, Mapping)
    }
    start = {k: v["data"] for k, v in batch.items() if gpu_stage._is_image(v)}
    names = None if source is None else {k: v for k, v in given.items() if isinstance(v, Mapping)}
    while (step := cursor.next(_described(out))) is not None:
        name, rows, calls, published, once, torch_step = step
        whole = len(rows) == b
        taken: dict = {}
        part = out if whole else {k: rows_of(v, rows, b, taken) for k, v in out.items()}
        held: dict[str, Any] = {}
        if torch_step is not None:
            names = untouched(out, batch) if names is None else names
            now = names | {k: v for k, (old, v) in hosted.items() if out.get(k) is old}
            now = now if whole else {k: rows_of(v, rows, b, taken) for k, v in now.items()}
            done = _torch_step(torch_step, part, now)
        else:
            calls = _host_maps(name, calls, rows, out, start, given)
            done, held = _native_stage(name, part, rows, calls, published, once)
        if whole:
            hosted |= {k: (done[k], v) for k, v in held.items()}
        else:
            if set(done) != set(out):
                raise UnevenBatchError(UNEVEN.format(name, "keys"))
            made: dict = {}
            done = {
                k: v if done[k] is part[k] else merged(name, k, v, done[k], rows, made)
                for k, v in out.items()
            }
        out = done
        if on_stage is not None:
            on_stage(name, out)
    result = ChainBatch(out)
    result.draws = cursor.counters
    return result


def _native_stage(
    name: str, part: dict[str, Any], rows: list[int], calls: list, published: list, once: list
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One planned stage on ``part``, the items ``rows`` of the batch: the batch after it, and the
    host values of the tensors it published."""
    dev = next(v["data"].device for v in part.values() if gpu_stage._is_image(v))
    if calls and calls[0][0] is None and name in _native.gpu_transform_ops():
        raise NotImplementedError(f"{name} runs per image, and its plan names none")
    served = {twin: kept for kept, twins in once for twin in twins}
    done = _each(name, {k: v for k, v in part.items() if k not in served}, calls, rows)
    for twin, kept in served.items():
        done[twin] = {
            **done[kept],
            **{k: part[twin][k] for k in ("path", "stem") if k in part[twin]},
        }
    done = {k: done[k] for k in [*(k for k in part if k in done), *done]}
    return done, publish(done, part, published, dev)


def run_chain_parts(
    chain: Any, batch: Mapping[str, Any], *, key: PlaneKey, host: Mapping[str, Any] | None = None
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
            {k: rows_of(v, [i], b, {}) for k, v in batch.items()},
            key=PlaneKey(key.root, key.pass_index, [key.samples[i]], [counters[i]]),
            host=None if host is None else {k: rows_of(v, [i], b, {}) for k, v in host.items()},
        )
        for i in range(b)
    ]
