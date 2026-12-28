"""The one dispatch point of a stage on a batch: the tensors' device picks the backend.

A CPU batch runs the host stage (the reference implementation, which the caller hands over as
``host``: the plane's stage object applied per item, or any callable on the batch). A CUDA batch
runs the CUDA backend (``gpu_stage.stage``). A CUDA batch reaching a stage with no CUDA path
raises naming the stage: nothing is copied to the host behind the caller's back. A device type
with no backend (ROCm, XPU, TPU, ...) raises the same way. The chosen backend is stamped into
``provenance["backends"][name]`` when a provenance mapping is given.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from typing import Any

#: device type -> launcher(name, batch, items, **kwargs); only CUDA is built.
_BACKENDS: dict[str, Callable[..., Any]] = {}


def _cuda_degrade(name: str, batch: Mapping[str, Any], items: Any, **kw: Any) -> Any:
    """``degrade:<source>/<axis>`` on ``batch[image]``; ``kw`` carries ``theta`` and
    ``master_seed`` (and ``inputs``), ``items`` the op's options."""
    from spectramr_io import gpu

    source, axis = name.removeprefix("degrade:").split("/", 1)
    if (source, axis) not in set(gpu.ops()):
        raise NotImplementedError(
            f"{name} has no CUDA path; it runs on the host only (a CUDA tensor never falls "
            "back to the host)"
        )
    image = kw.pop("image", "input")
    out = dict(batch)
    out[image] = gpu.degrade(
        source,
        axis,
        batch[image],
        kw.pop("theta"),
        kw.pop("master_seed"),
        options=items or None,
        **kw,
    )
    return out


def _cuda(name: str, batch: Mapping[str, Any], items: Any, **kw: Any) -> Any:
    from spectramr_io import gpu, gpu_stage

    if not gpu.available():
        raise NotImplementedError(
            f"{name}: the batch is on CUDA and this spectramr_io was built without the CUDA "
            "backend (--features cuda); it never copies the batch to the host"
        )
    if name.startswith("degrade:"):
        return _cuda_degrade(name, batch, items, **kw)
    if name not in gpu_stage.stage_ops():
        raise NotImplementedError(
            f"{name} has no CUDA path; it runs on the host only. Move the batch to the CPU "
            "explicitly to run it there (a CUDA tensor never falls back to the host)"
        )
    return gpu_stage.stage(name, batch, items, **kw)


_BACKENDS["cuda"] = _cuda


def device_of(*tensors: Any, device: Any = None, op: str = "op") -> Any:
    """The one device of ``tensors``, or the explicit ``device`` for an op with no input tensor.

    Mixed devices, a non-tensor, a tensor-less call and a device type with no backend (meta,
    ROCm, ...) raise naming ``op``. ``device`` given with tensors must equal theirs.
    """
    import torch

    if device is None and len(tensors) == 1 and isinstance(tensors[0], torch.Tensor):
        dev = tensors[0].device  # the common call: one tensor on a CPU or an indexed device
        if dev.type == "cpu" or (dev.type in _BACKENDS and dev.index is not None):
            return dev
    found = [t for t in tensors if t is not None]
    for t in found:
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{op}: expected tensors, got {type(t).__name__}")
    devs = {normalise(t.device) for t in found}
    if device is not None:
        devs.add(normalise(torch.device(device)))
    if len(devs) > 1:
        names = sorted(map(str, devs))
        raise ValueError(f"{op}: the call mixes devices {names}; move them to one")
    if not devs:
        raise ValueError(f"{op}: no tensor and no device= given, so no device is named")
    dev = devs.pop()
    if dev.type != "cpu" and dev.type not in _BACKENDS:
        raise NotImplementedError(
            f"{op}: no {dev.type} backend; spectramr_io runs CPU and CUDA "
            f"({sorted(_BACKENDS)}), and never copies a {dev.type} tensor to the host"
        )
    return dev


def by_backend(t: Any, values: Mapping[str, Any]) -> Any:
    """The entry of ``values`` for the backend of ``t``, such as a measured cost: ``{"cuda": 1000,
    "cpu": 250}``. A backend without one raises."""
    kind = device_of(t, op="by_backend").type
    if kind not in values:
        raise NotImplementedError(f"no value for the {kind} backend, only for {sorted(values)}")
    return values[kind]


@contextmanager
def exact_products(t: Any) -> Iterator[None]:
    """Products of float32 on ``t``'s device as they are, also where a training allows TF32 or
    autocasts to float16. Both settings are restored."""
    import torch

    flags, kind = torch.backends.cuda.matmul, t.device.type
    if not (flags.allow_tf32 or torch._C._is_any_autocast_enabled()):  # one device only from torch 2.4
        return (yield)  # nothing to switch off: a guard inside another costs next to nothing
    before, flags.allow_tf32 = flags.allow_tf32, False
    try:
        with torch.autocast(kind, enabled=False):
            yield
    finally:
        flags.allow_tf32 = before


def normalise(dev: Any) -> Any:
    """``dev`` with an index-less CUDA device resolved to the current ordinal: the one spelling."""
    import torch

    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def frame(device: Any) -> tuple[int, int]:
    """(ordinal, raw stream handle) of ``device``'s current CUDA stream, the one spelling every
    launch uses (``_cuda_getCurrentRawStream``; ``current_stream().cuda_stream`` costs ~15 us)."""
    import torch

    dev = normalise(device if isinstance(device, torch.device) else torch.device(device))
    if dev.type != "cuda":
        raise ValueError(f"frame() needs a CUDA device, got {dev}")
    return dev.index, int(torch._C._cuda_getCurrentRawStream(dev.index))


def refuse_host_threads(op: str, threads: Any) -> None:
    """A CUDA entry with no host thread pool raises on ``threads`` rather than ignoring it."""
    if threads is not None:
        raise ValueError(
            f"{op}: threads is a host knob; the CUDA path has no thread pool, so threads="
            f"{threads!r} would be ignored (pass threads=None on CUDA)"
        )


def require_no_grad(*tensors: Any, op: str = "op") -> None:
    """The gradient boundary: these ops are not differentiable, so a tensor that requires grad
    raises rather than being silently detached."""
    for t in tensors:
        if getattr(t, "requires_grad", False):
            raise ValueError(
                f"{op}: an input requires grad; spectramr_io ops are not differentiable"
            )


def resolved(t: Any) -> Any:
    """``t`` with torch's lazy conj/neg flags applied to its values; ``t`` itself when neither is
    set. A kernel reads by pointer and never sees the flags."""
    return t.resolve_conj().resolve_neg()


def require_host(t: Any, op: str = "op") -> Any:
    """A detached contiguous CPU tensor, or a raise naming ``op``: a host-only entry never copies."""
    import torch

    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{op}: expected a tensor, got {type(t).__name__}")
    dev = device_of(t, op=op)
    if dev.type != "cpu":
        raise NotImplementedError(
            f"{op}: a {dev.type} tensor has no path here; it never falls back to the host"
        )
    return resolved(t.detach().contiguous())


def require_cuda(t: Any, op: str = "op") -> Any:
    """A detached contiguous CUDA tensor, or a raise naming ``op``: a device entry never uploads."""
    import torch

    if isinstance(t, torch.Tensor) and t.is_cuda:
        return resolved(t.detach().contiguous())  # the common call; refusals are below
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{op}: expected a tensor, got {type(t).__name__}")
    dev = device_of(t, op=op)  # refuses a device type with no backend by name
    raise NotImplementedError(f"{op}: the CUDA entry takes a CUDA tensor, got {dev.type}")


def place_on(t: Any, x: Any, op: str = "op", name: str = "argument") -> Any:
    """Tensor argument ``t`` of an op on ``x``'s device: ``t`` itself when it is there already,
    a pinned non-blocking upload of a host ``t`` for a CUDA ``x``. Any other pairing raises
    naming ``op``: a device tensor is never read back or moved between devices."""
    dt, dx = normalise(t.device), normalise(x.device)
    if dt == dx:
        return t
    if dt.type == "cpu" and dx.type == "cuda":
        return t.pin_memory().to(dx, non_blocking=True)
    raise ValueError(f"{op}: {name} on {t.device} for x on {x.device}")


def empty_out(x: Any, shape: Any = None, dtype: Any = None) -> Any:
    """A fresh C-contiguous output on ``x``'s device (``x``'s shape and dtype unless given): the
    one allocator of a native kernel's output. ``torch.empty_like`` keeps a permuted input's
    strides, and the kernel writes row-major."""
    import torch

    shape = tuple(x.shape) if shape is None else tuple(shape)
    return torch.empty(shape, dtype=x.dtype if dtype is None else dtype, device=x.device)


def refuse_flagged(t: Any, op: str = "op") -> Any:
    """``t``, a buffer a native kernel writes; raises on a lazy conj/neg flag, since the raw
    values written would read back conjugated or negated."""
    if t.is_conj() or t.is_neg():
        raise ValueError(f"{op}: the output buffer carries a lazy conj/neg flag")
    return t


def require_dense_out(t: Any, op: str = "op") -> Any:
    """``t``, a buffer a native kernel writes in place; raises unless it is C-contiguous, since a
    contiguous copy would take the writes and leave ``t`` unwritten. A flagged ``t`` raises
    (:func:`refuse_flagged`)."""
    refuse_flagged(t, op)
    if not t.is_contiguous():
        raise ValueError(
            f"{op}: the output buffer must be C-contiguous, got strides {tuple(t.stride())} for "
            f"shape {tuple(t.shape)}; allocate it with dispatch.empty_out"
        )
    return t


@dataclass(frozen=True)
class DrawKey:
    """The key of one draw: ``(master_seed, role, op, epoch, sample, draw)``."""

    master_seed: Any
    role: str
    op: str
    epoch: int
    sample: str
    draw: str = "0"

    def seed(self) -> int:
        from spectramr_io import _native

        root = _native.plane_role_seed(self.master_seed, self.role)
        return _native.plane_draw_seed(root, self.epoch, self.sample, self.op, self.draw)


def device_type(batch: Mapping[str, Any], op: str = "apply") -> str:
    """The one device type of the batch's tensors; mixed devices raise."""
    import torch

    meta = ("file_id", "slice_index")  # host-side per-item values, read without a sync
    ts = [v for k, v in batch.items() if isinstance(v, torch.Tensor) and k not in meta]
    return device_of(*ts, op=op).type


@cache
def _op_modules() -> tuple[Any, Any, Any]:
    import spectramr_io
    from spectramr_io import coverage, gpu

    return spectramr_io, coverage, gpu


def op(
    name: str,
    *tensors: Any,
    device: Any = None,
    provenance: MutableMapping[str, Any] | None = None,
    **kw: Any,
) -> Any:
    """Run tensor op ``name`` of ``coverage.TENSOR_OPS`` on the backend of the tensors' device.

    The table names the entry of each backend: a callable, or the name of a ``spectramr_io``
    function (native or lazy adapter). A CPU call is ``entry(*tensors, **kw)``; a CUDA call adds
    ``frame=(ordinal, stream)``. An op with no CUDA entry, or a build without the CUDA backend,
    raises naming the op: nothing is copied to the host.
    """
    spectramr_io, coverage, gpu = _op_modules()
    table = coverage.TENSOR_OPS
    if name not in table:
        raise KeyError(f"unknown op {name!r}; the table lists {sorted(table)}")
    dev = device_of(*tensors, device=device, op=name)
    require_no_grad(*tensors, op=name)
    entry = table[name].get(dev.type)
    if entry is None:
        raise NotImplementedError(
            f"{name} has no {dev.type} path; a CUDA tensor never falls back to the host"
        )
    fn = entry if callable(entry) else getattr(spectramr_io, entry)
    if dev.type == "cuda":
        if name not in coverage.CUDA_THREADS:  # before gpu.init: a refusal needs no GPU
            refuse_host_threads(name, kw.get("threads", getattr(kw.get("req"), "threads", None)))
        if not gpu.available():
            raise NotImplementedError(
                f"{name}: the tensors are on CUDA and this spectramr_io was built without the "
                "CUDA backend (--features cuda)"
            )
        kw["frame"] = frame(dev)
    out = fn(*tensors, **kw)
    if provenance is not None:
        provenance.setdefault("backends", {})[name] = dev.type
    return out


def apply(
    name: str,
    batch: Mapping[str, Any],
    items: Mapping[str, Any] | Iterable[Mapping[str, Any]],
    *,
    host: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    provenance: MutableMapping[str, Any] | None = None,
    **kw: Any,
) -> Mapping[str, Any]:
    """Run stage ``name`` on ``batch`` with the backend of the batch's device.

    ``name`` is a stage kind (``AcquiredMeasurement``) or a degradation
    (``degrade:<source>/<axis>``, the same names the coverage gate lists). ``host`` is the CPU
    path; ``kw`` (``seeds``, ``image``, ``meta``; ``theta``, ``master_seed`` for a degradation)
    go to the device backend.
    """
    dev = device_type(batch, name)
    if dev == "cpu":
        if host is None:
            raise ValueError(f"{name}: a CPU batch runs the host stage; pass host=")
        out = host(batch)
    elif dev in _BACKENDS:
        out = _BACKENDS[dev](name, batch, items, **kw)
    else:
        raise NotImplementedError(
            f"{name}: no {dev} backend; spectramr_io runs CPU and CUDA "
            f"({sorted(_BACKENDS)}), and never copies a {dev} batch to the host"
        )
    if provenance is not None:
        provenance.setdefault("backends", {})[name] = dev
    return out
