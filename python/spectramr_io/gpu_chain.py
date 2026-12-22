"""The compound degradation chain on a device batch (``--features cuda`` wheel).

The device sibling of ``DegradationChain.apply_into``: ``links`` are the ``(axis, theta)`` pairs of
a chain (each optionally with its axis kwargs), validated here by the host :class:`~spectramr_io.degradation_chain.DegradationChain` (axis,
theta and ``requirements`` checks) before anything is enqueued, each link is seeded as ``degrade_into`` seeds it, the batch stays on the
device between links, a real input is lifted once and ``|y|`` is written once, at the end. torch
owns every buffer and the stream, as in :mod:`spectramr_io.gpu`; nothing waits for the host.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from spectramr_io import _native, dispatch, gpu, gpu_status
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
