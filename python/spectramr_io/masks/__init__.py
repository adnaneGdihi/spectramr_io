"""The masks API of spectramr_io: one module for every mask the native crate draws.

Array level (numpy, in place, ``*_into``): families ``mask_into`` / ``mask_batch_into``, line sets
``line_mask_into``, ``first_drop_into``, repetition pairs ``rep_*``, trajectories
``trajectory_bins`` / ``trajectory_mask_into`` / ``nufft_trajectory*``, SLE ``sle_*`` and Poisson
``poisson_*``. Any name of the native ``_masks`` namespace is served here; a build without the
``parity`` feature lacks only the ordering (``trajectory_*``, ``rep_*``) and SLE trace bindings.

Tensor level: ``trajectory`` (``(traj (2, N), dcf (N,))`` on a device), ``timestep_masks`` / ``cascade`` / ``schedule_factors`` (the cold-diffusion masks of
``timestep.rs``) and the acquired-line budget (``rank_lines`` ... ``core_budget_defect``, the port
of ``acquired_line_budget.py``). Only mask generation lives here; the use of a mask inside
``q_sample`` (``x_start * mask``) stays torch, so nothing is differentiated through these calls.

``timestep_masks`` is item ``b`` = the family's mask at ``timesteps[b]`` for draw ``indices[b]``;
``cascade`` is the whole ``(T, 1, H, W)`` table of one draw (gather from it on the device with
``table.index_select(0, t)``). Given the owner's draws (``draws=``, the cascade, each sample's
support, the per-seed ``randperm`` shuffles) the result is bitwise the owner's; the native stream is
equal to the owners' torch draws in distribution only. Equal ranking keys break by index, where the
owner's ``argsort`` leaves ties unspecified.

Backends. ``backend`` is the one device check: ``cpu`` serves; a CUDA tensor runs on the device
entry of its op (timestep masks and the budget through ``_family``, bitwise the host's per
``(seed, index)``; a datum the host raises on lands in ``gpu_status``). A trajectory on CUDA is built
on the device (``trajectory``); Poisson, SLE and k-t masks run on a CPU or a CUDA tensor through
``poisson_batch``, ``bisect_radius``, ``sle_budget_batch`` and ``kt_batch``, the same
``(seed, index)`` draws on either. A build without
``--features cuda`` raises ``NotImplementedError`` naming the op; any other device raises
``ValueError``. A CUDA tensor never falls back to the host, and nothing is copied to the host.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from spectramr_io import _native

__all__ = [
    "acquired_budget",
    "backend",
    "bisect_radius",
    "budget_lines",
    "cascade",
    "core_budget_defect",
    "dynamic_lines",
    "kt_batch",
    "placed",
    "poisson_batch",
    "rank_bins",
    "rank_lines",
    "refuse_threads",
    "resolve",
    "schedule_factors",
    "sle_budget_batch",
    "static_mask",
    "timestep_masks",
    "trajectory",
]

# Ops with a CUDA path -> their native entry; without it the op's reason raises.
_DEVICE_ENTRY = {
    "timestep": "gpu_masks_family",
    "budget": "gpu_masks_budget_rank",
    "trajectory": "traj_cuda_build",
    "poisson": "gpu_poisson_masks",
    "sle": "gpu_sle_budget",
    "kt": "gpu_kt_mask",
}
# op -> (what a refusal calls it, why CUDA raises): the CUDA raises of this module, by name.
_OPS: dict[str, tuple[str, str]] = {
    "timestep": ("timestep-mask", "timestep masks on CUDA need a build with `--features cuda`"),
    "budget": ("acquired-line budget", "the CUDA budget needs a build with `--features cuda`"),
    "trajectory": (
        "trajectory",
        "trajectories on CUDA need the device builder: rebuild spectramr_io with `--features cuda`",
    ),
    "sle": ("SLE-budget", "the SLE budget masks need a build with `--features cuda`"),
    "kt": ("k-t mask", "the k-t masks need a build with `--features cuda`"),
    "poisson": ("Poisson-mask", "Poisson-disc masks need a build with `--features cuda`"),
}


def _masks() -> Any:
    try:
        return _native._masks
    except AttributeError:  # pragma: no cover - a build without the namespace
        raise RuntimeError("spectramr_io was built without the masks bindings") from None


def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    try:
        return getattr(_masks(), name)
    except AttributeError:
        raise AttributeError(
            f"spectramr_io.masks has no {name!r}; the ordering (`trajectory_bins`, `rep_*`) and SLE "
            "trace bindings need a `--features parity` build"
        ) from None


def __dir__() -> list[str]:
    return sorted(set(globals()) | {n for n in dir(_masks()) if not n.startswith("_")})


def _require(name: str) -> Any:
    fn = getattr(_masks(), name, None)
    if fn is None:
        raise RuntimeError(
            f"spectramr_io was built without the mask bindings ({name}); rebuild with "
            "`--features parity`"
        )
    return fn


def _devices(where: tuple[Any, ...], op: str) -> tuple[set[torch.device], str]:
    """The devices ``where`` names and their one kind, without touching the GPU; an unknown op or
    mixed kinds raise."""
    if op not in _OPS:
        raise ValueError(f"unknown mask op {op!r}; one of {sorted(_OPS)}")
    raw = {torch.device(getattr(x, "device", x)) for x in where}
    kinds = {d.type for d in raw}
    if len(kinds) > 1:
        label = _OPS[op][0]
        raise ValueError(f"the {label} inputs mix devices {sorted(kinds)}; move them to one first")
    return raw, kinds.pop() if kinds else "cpu"


def refuse_threads(*where: Any, op: str, entry: str, threads: int | None) -> None:
    """Raise on ``threads`` for a CUDA request of ``entry`` before :func:`resolve` initialises the
    GPU: the device path has no host thread pool."""
    from spectramr_io import dispatch

    if _devices(where, op)[1] == "cuda":
        dispatch.refuse_host_threads(entry, threads)


def resolve(*where: Any, op: str) -> torch.device:
    """The one device of ``where`` (devices, names, tensors), an index-less CUDA device resolved
    to its current ordinal, so every mask entry names a CUDA device once.

    A CUDA device on an op in a build without ``--features cuda`` raises ``NotImplementedError``
    naming ``op``; mixed or other devices raise ``ValueError``.
    """
    from spectramr_io import dispatch

    raw, kind = _devices(where, op)
    label, why = _OPS[op]
    if kind == "cuda":
        if not hasattr(_masks(), _DEVICE_ENTRY.get(op, "")):
            raise NotImplementedError(why)
        devs = {dispatch.normalise(d) for d in raw}
        if len(devs) > 1:
            names = sorted(map(str, devs))
            raise ValueError(f"the {label} inputs mix devices {names}; move them to one first")
        from spectramr_io import gpu

        gpu.init()
        return devs.pop()
    if kind != "cpu":
        raise ValueError(f"no {label} backend for device type {kind!r}; use cpu")
    return raw.pop() if raw else torch.device("cpu")


def backend(*where: Any, op: str) -> str:
    """``"cpu"`` or ``"cuda"``: the type of :func:`resolve`'s device."""
    return placed(*where, op=op)[1]


def placed(*where: Any, op: str) -> tuple[torch.device, str]:
    """:func:`resolve`'s device and its type, resolved once, so a mask entry branches on the type
    without reading a device itself (the device-switch scan keeps that read here)."""
    dev = resolve(*where, op=op)
    return dev, dev.type


def _ints(x: Any, name: str) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().reshape(-1).to("cpu")
    a = np.ascontiguousarray(np.asarray(x).reshape(-1))
    if a.dtype.kind not in "iu":
        raise TypeError(f"{name} must be integers, got {a.dtype}")
    return a.astype(np.int64, copy=False)


from spectramr_io.masks._budget import (  # the submodules read `backend` from this module
    acquired_budget,
    budget_lines,
    cascade,
    core_budget_defect,
    dynamic_lines,
    rank_bins,
    rank_lines,
    schedule_factors,
    timestep_masks,
)
from spectramr_io.masks._device import (
    bisect_radius,
    kt_batch,
    poisson_batch,
    sle_budget_batch,
)
from spectramr_io.masks._static import static_mask
from spectramr_io.masks._traj import trajectory
