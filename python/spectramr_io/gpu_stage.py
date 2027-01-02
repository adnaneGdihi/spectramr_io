"""Subject-level stages on a batch dict of CUDA tensors: a dict in, a dict out.

Each stage declares its outputs (key, shape, dtype) for the batch it is given; this module
allocates them through torch's caching allocator on the current stream, with the status vector
and the workspace, and enqueues the stage. Nothing waits for it and nothing is copied to the host.
A single-output stage transform (``gpu.transform_ops()``) is the degenerate case: it reads and
writes ``image``.

The batch contract: an image entry is the host items stacked, ``(B, C, X, Y, Z)`` or
``(B, C, X, Y)`` for a 2-D image; a 0-d per-item entry comes back as ``(B,)``. Non-tensor
entries the stage reads (``file_id``, ``slice_index``) are taken from the batch as host values
(a list or tuple of ``B`` values, or a CPU tensor); a CUDA tensor there would need a host sync
and raises, so pass ``meta`` instead.

An image may also come as the host collate's image dict (``path``, ``stem``, ``type``, ``data``,
``affine``) with ``data`` on the device. Its ``data`` is the image tensor; its ``affine`` (the
collate's ``(B, 4, 4)`` float64 array, the host copy) reaches the stage as item meta
``"<key>.affine"`` for planning and, when the stage reads it on the device, as the input
``"<key>.affine"`` (uploaded from pinned memory without waiting); its ``type``
(``intensity``/``label``) as item meta ``"<key>.type"``. A stage that writes ``"<key>.affine"``
replaces the dict's ``affine`` with a device tensor; the dict's other fields pass through. An
image the stage creates comes back as its source's dict (the plan's ``like`` rows) with its own
data and ``type``.

Data checks the host stage raises on (an empty slice, a swapped phase-encode axis, an ACS band
filling the line budget) cannot raise here without waiting for the device. The stage writes one
``int32`` status per item instead (0 where the host would have passed): it is folded into the
device's status record (``gpu.check()``, see ``gpu_status``) and kept on the result as
``DeviceBatch.status``; ``DeviceBatch.check()`` waits for it and raises the host's own message.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from typing import Any

from spectramr_io import _native, dispatch, gpu, gpu_status

_META_KEYS = (
    "file_id",
    "slice_index",
    "measurement_grid",
    "coil_maps_calibration",
    "kspace_log_scaled",
    "coil_maps_source",
    "bart_flip_layout",
    "bart_layout",
)


class DeviceBatch(dict):
    """A batch dict produced by a device stage; ``status`` is the stage's per-item status.

    ``provenance`` is the stage's record of what it did (the per-stage provenance owner for
    device stages): ``stage``, ``backend``, and ``mask_source`` when a masked mode read the
    batch entry ``<image>.mask``.
    """

    stage: str = ""
    backend: str = "cuda"
    provenance: dict = {}
    status: Any = None
    _aux: Any = None
    _ids: tuple[str, ...] = ()
    _items: tuple[dict, ...] = ()
    _call: int = 0
    _image: str = "input"

    def check(self) -> DeviceBatch:
        """Wait for the status vector, warn the host's text for each distinct warning, and raise
        the host's message for the first failed item."""
        if self.status is None:
            return self
        codes = self.status.cpu().tolist()  # the one, explicit, host sync
        gpu_status.forget(self._call, self.status.device)  # handled here, not again by gpu.check()
        if not any(codes):
            return self
        aux = self._aux.cpu().tolist()  # a nonzero code only
        texts = [self._text(k, code, aux[k]) for k, code in enumerate(codes) if code < 0]
        for text in dict.fromkeys(texts):  # once per call, as the host's warnings filter shows it
            warnings.warn(text, RuntimeWarning, stacklevel=2)
        for k, code in enumerate(codes):
            if code > 0:
                raise ValueError(self._text(k, code, aux[k]))
        return self

    def _text(self, k: int, code: int, aux: list[float]) -> str:
        fid = gpu_status.item_id(self._ids, k)
        opts = self._items[k] if k < len(self._items) else None
        return _native.gpu_stage_message(
            self.stage, int(code), fid, tuple(aux), opts, image=self._image
        )


def stage_ops() -> list[str]:
    """Every stage the CUDA backend runs on a batch dict."""
    gpu._require_build()
    return list(_native.gpu_stage_ops())


def _host_values(key: str, v: Any, b: int) -> list[Any]:
    import torch

    if isinstance(v, torch.Tensor):
        if v.device.type != "cpu":
            raise ValueError(
                f"batch[{key!r}] is a {v.device.type} tensor; reading it would wait for the "
                "device. Pass meta=[{...}] with host values instead"
            )
        # One value per item, or one row per item (``measurement_grid``).
        v = (v if v.ndim > 1 and v.numel() != b else v.reshape(-1)).tolist()
    if isinstance(v, (str, int, float)) or v is None:
        v = [v] * b
    v = list(v)
    if len(v) != b:
        raise ValueError(f"batch[{key!r}] holds {len(v)} values for a batch of {b}")
    return v


def _meta(batch: Mapping[str, Any], b: int, meta: Iterable[Mapping[str, Any]] | None,
          name: str = "", stamps: Iterable[str] = ()):
    """Each item's meta: ``meta`` as given, else the batch's standing keys plus the stamps the
    stage names (``gpu_stage_stamps``). A stamp in the batch that given meta leaves out raises:
    the stage would read it as absent."""
    stamps = [k for k in stamps if k in batch]
    if meta is not None:
        out = [dict(m) for m in meta]
        if len(out) != b:
            raise ValueError(f"{len(out)} meta entries for a batch of {b}")
        for key in stamps:
            if any(key not in m for m in out):
                raise ValueError(
                    f"{name}: the batch carries the stamp {key!r} the stage reads, but the meta "
                    "given leaves it out"
                )
        return out
    out = [{} for _ in range(b)]
    for key in (*_META_KEYS, *stamps):
        if key in batch:
            for k, v in enumerate(_host_values(key, batch[key], b)):
                out[k][key] = v.item() if getattr(v, "ndim", None) == 0 else v
    return out


def _is_image(v: Any) -> bool:
    import torch

    return isinstance(v, Mapping) and isinstance(v.get("data"), torch.Tensor) and v["data"].is_cuda


def _image_meta(key: str, v: Mapping[str, Any], b: int, entries: list[dict]) -> None:
    """The collate's per-item ``type`` and host ``affine`` of image ``key`` as item meta."""
    kinds, affine = v.get("type"), v.get("affine")
    if kinds is not None:
        for k, t in enumerate(_host_values(f"{key}.type", kinds, b)):
            entries[k][f"{key}.type"] = t
    if affine is not None and not (hasattr(affine, "is_cuda") and affine.is_cuda):
        rows = [[float(x) for x in a.reshape(-1).tolist()] for a in affine]
        if len(rows) != b:
            raise ValueError(f"batch[{key!r}]['affine'] holds {len(rows)} affines for {b} items")
        for k, r in enumerate(rows):
            entries[k][f"{key}.affine"] = r


def stage(
    name: str,
    batch: Mapping[str, Any],
    items: Mapping[str, Any] | Iterable[Mapping[str, Any]],
    *,
    seeds: Iterable[int] | None = None,
    image: str = "input",
    meta: Iterable[Mapping[str, Any]] | None = None,
    rows: Iterable[int] | None = None,
    _piece: bool = False,
) -> DeviceBatch:
    """Stage ``name`` on ``batch``; returns a new dict with the stage's outputs set.

    ``items`` holds each item's stage options (one mapping for all, or ``B`` of them), as
    ``gpu.transform`` takes them; ``seeds`` are the items' stream keys for a stage that draws
    through them. ``rows`` are the items' positions in the caller's own batch, which a status
    text names when the batch has no ``file_id``. Unsupported layouts and stages raise by name. ``_piece`` (parity builds, tests
    only) runs a stage whose device path is written but not yet registered.
    """
    import torch

    gpu.init()
    images = {k: v for k, v in batch.items() if _is_image(v)}
    tensors = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor) and v.is_cuda}
    tensors |= {k: v["data"] for k, v in images.items()}
    if not tensors:
        raise ValueError(
            f"{name}: the batch holds no CUDA tensor; the device stage never runs on the host"
        )
    devs = {v.device for v in tensors.values()}
    if len(devs) != 1:
        raise ValueError(f"{name}: the batch spans devices {sorted(map(str, devs))}")
    dev = devs.pop()
    b = next(iter(tensors.values())).shape[0] if next(iter(tensors.values())).dim() else 0
    per = [dict(items)] * b if isinstance(items, Mapping) else [dict(i) for i in items]
    entries = _meta(batch, b, meta, name, _native.gpu_stage_stamps(name, per))
    for k, v in images.items():
        _image_meta(k, v, b, entries)
        if v.get("affine") is not None:
            a = torch.as_tensor(v["affine"], dtype=torch.float64)
            # A host affine stays here: gpu_stage_run uploads it only when the plan reads it.
            tensors[f"{k}.affine"] = a.to(dev) if a.is_cuda else a
    keys = None if seeds is None else [int(s) for s in seeds]
    at = range(b) if rows is None else rows
    ids = tuple(str(e.get("file_id", f"item {k}")) for k, e in zip(at, entries, strict=True))
    # One crossing: plan, allocate, reserve the status record and launch; nothing waits.
    reads, outs, cells, host, drops, like, warns, call = _native.gpu_stage_run(
        name, [(k, dispatch.resolved(v)) for k, v in tensors.items()], per, entries, ids, dev,
        dispatch.frame(dev)[1], image=image, seeds=keys, piece=_piece,
    )  # fmt: skip
    out = dict(outs)
    status = aux = None
    if cells is not None:  # int32 (B,) codes, then two float64 aux per item from byte 8 ceil(B / 2)
        status, aux = cells[:b], cells[2 * ((b + 1) // 2) :].view(torch.float64).view(b, 2)
    res = DeviceBatch(batch)
    for k in drops:  # consumed by the stage, as the host stage removes them
        res.pop(k, None)
    _merge_outputs(res, images, out, host, like, b)
    res.stage, res.status, res._aux = name, status, aux
    res.provenance = {"stage": name, "backend": "cuda"}
    if f"{image}.mask" in reads:
        res.provenance["mask_source"] = f"{image}.mask"
    res._ids, res._items, res._call, res._image = ids, tuple(per), call, image
    if status is not None:
        gpu_status.landed(dev)
    for m in warns:  # the host stage's RuntimeWarnings, as often as the host raises them
        warnings.warn(m, RuntimeWarning, stacklevel=2)
    return res


def _fields(res, key):
    v = res.get(key)
    return v if isinstance(v, dict) else {}


def _merge_outputs(res, images, out, host, like, b):
    """The stage's outputs and host entries into ``res``, the one place image dicts are built.

    A ``like`` row ``(new, source, kind)`` decides which dict a new image starts from: the
    source's, with ``type`` set to ``kind`` (kept when empty). On top of that, ``<key>`` and
    ``<key>.affine`` set an image dict's data and affine; an ``.affine`` output for a key with no
    image and no ``like`` row makes a new image dict; a host entry ``<key>.<field>`` sets that
    field of an image dict."""
    for new, src, kind in like:
        if src in images and new in out:
            res[new] = {**images[src], **({"type": [kind] * b} if kind else {})}
    made = {k.partition(".")[0] for k in out if k.endswith(".affine")} - set(images)
    made |= {new for new, src, _ in like if src in images and new in out}
    for k, v in out.items():
        key, _, field = k.partition(".")
        if (key in images or key in made) and field in ("", "affine"):
            res[key] = {**_fields(res, key), (field or "data"): v}
        else:
            res[k] = v
    for k, v in host:
        key, _, field = k.partition(".")
        if field and isinstance(res.get(key), dict):
            res[key] = {**res[key], field: list(v)}
        else:  # collated as the host collate would (an int column is a tensor, text a list)
            res[k] = _native.plane_collate([{k: x} for x in v])[k]
