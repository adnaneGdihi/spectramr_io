"""The one dispatch point of a stage on a batch: the tensors' device picks the backend.

A CPU batch runs the host stage (the reference implementation, which the caller hands over as
``host``: the plane's stage object applied per item, or any callable on the batch). A CUDA batch
runs the CUDA backend (``gpu_stage.stage``). A CUDA batch reaching a stage with no CUDA path
raises naming the stage: nothing is copied to the host behind the caller's back. A device type
with no backend (ROCm, XPU, TPU, ...) raises the same way. The chosen backend is stamped into
``provenance["backends"][name]`` when a provenance mapping is given.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, MutableMapping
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


def device_type(batch: Mapping[str, Any]) -> str:
    """The one device type of the batch's tensors; mixed devices raise."""
    import torch

    meta = ("file_id", "slice_index")  # host-side per-item values, read without a sync
    types = {v.device.type for k, v in batch.items() if isinstance(v, torch.Tensor) and k not in meta}
    if len(types) > 1:
        raise ValueError(f"the batch mixes devices {sorted(types)}; move it to one first")
    if not types:
        raise ValueError("the batch holds no tensor, so it names no device")
    return types.pop()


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
    dev = device_type(batch)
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
