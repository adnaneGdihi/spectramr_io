"""M4Raw NEX averaging: the registered phase-aligned mean of a repetition group, and its files.

``average_reps`` is ``_average_reps(reps, "phase_aligned_mean", shifts=group_shifts(...))`` of the
owner: the shifts of every repetition against the first are estimated on the central window, each
later repetition is translated onto the first, then every repetition is phase-aligned onto the
first and averaged. ``average_group``, ``average_split`` and ``group_split`` are
``nex_averaging``'s, writing ``<subject>_<contrast>00.h5`` with the ``nex_*`` attributes.

* The tensor's device picks the backend: numpy arrays and CPU tensors run the host code (complex64
  or complex128), CUDA tensors the device code (complex64; complex128 raises). Neither falls back
  to the other; ``NexAverage.backend`` stamps which ran.
* On CUDA the ``n x 2`` shifts come back to the host (one small download that synchronises the
  stream): the file stamps them. Reading a file and writing the average are host work, so
  ``average_group`` copies the repetitions to ``device`` and the average back; ``device`` has no
  default, so a run names where it runs.
* ``registration`` is ``"translation"`` or ``"none"`` (average as acquired, zero shifts); anything
  else raises. Files are always registered by translation, as the owner writes them.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from spectramr_io import _native

__all__ = [
    "AVERAGE_MODE",
    "AVERAGE_REGISTRATION",
    "NEX_AVERAGE_REPETITION",
    "NexAverage",
    "average_group",
    "average_reps",
    "average_split",
    "group_split",
    "parse_m4raw_file_id",
    "read_kspace",
]

AVERAGE_MODE = "phase_aligned_mean"
AVERAGE_REGISTRATION = "translation"
#: The counter of a group's average; M4Raw numbers its acquisitions from ``01``.
NEX_AVERAGE_REPETITION = "00"
NEX_REGISTRATION_ATTR = "nex_registration"
_REPETITION_DIGITS = 2


@dataclass(frozen=True)
class NexAverage:
    """An average and what it was registered with (for provenance)."""

    kspace: Any
    shifts: np.ndarray
    window: tuple[int, int]
    backend: str
    registration: str


def _wrap(info: dict, kspace: Any, registration: str) -> NexAverage:
    shifts = np.asarray(info["shifts"], dtype=np.float64).reshape(-1, 2)
    return NexAverage(kspace, shifts, tuple(info["window"]), info["backend"], registration)


def average_reps(
    reps: Sequence[Any], *, registration: str = AVERAGE_REGISTRATION, threads: int | None = None
) -> NexAverage:
    """The registered phase-aligned mean of ``reps``, each ``(S, C, H, W)`` complex, on their device."""
    reps = list(reps)
    if not reps:
        raise ValueError("[M4Raw] _average_reps received no repetitions to average.")
    if all(isinstance(r, np.ndarray) for r in reps):
        info = _native.nex_average_cpu([np.ascontiguousarray(r) for r in reps], registration, threads=threads)
        return _wrap(info, info.pop("kspace"), registration)
    import torch

    if not all(isinstance(r, torch.Tensor) for r in reps):
        raise TypeError("repetitions must all be numpy arrays or all be torch tensors")
    kind = {r.device for r in reps}
    if len(kind) != 1:
        raise ValueError(f"repetitions must share one device, got {sorted(map(str, kind))}")
    device = reps[0].device
    if device.type == "cpu":
        info = _native.nex_average_cpu(
            [r.detach().contiguous().numpy() for r in reps], registration, threads=threads
        )
        return _wrap(info, torch.from_numpy(info.pop("kspace")), registration)
    if device.type != "cuda":
        raise NotImplementedError(f"NEX averaging has no {device.type} path; it runs on cpu and cuda")
    return _cuda(reps, registration)


def _cuda(reps: list[Any], registration: str) -> NexAverage:
    import torch

    from spectramr_io import gpu

    if any(r.dtype != torch.complex64 for r in reps):
        raise NotImplementedError(
            "the CUDA NEX average takes complex64 k-space (cuFFT here is C2C); "
            "it does not copy to the host or narrow the dtype behind the caller's back"
        )
    gpu.init()
    reps = [r.detach().contiguous() for r in reps]
    shape = tuple(reps[0].shape)
    device, stream = reps[0].device.index, torch.cuda.current_stream(reps[0].device).cuda_stream
    need = _native.gpu_nex_workspace(len(reps), shape, device, stream)
    work = torch.empty(need + 256, dtype=torch.uint8, device=reps[0].device)
    off = -work.data_ptr() % 256
    out = torch.empty(shape, dtype=torch.complex64, device=reps[0].device)
    info = _native.gpu_nex_average(
        device, stream, [r.data_ptr() for r in reps], out.data_ptr(), shape,
        work.data_ptr() + off, need, registration,
    )  # fmt: skip
    return _wrap(info, out, registration)


def read_kspace(path: str | Path) -> np.ndarray:
    """``(S, C, H, W)`` complex64 k-space of an M4Raw file (``kspace_to_complex64``)."""
    raw = _native.read_hdf5(str(path), "kspace")[0]
    if np.iscomplexobj(raw):
        return np.ascontiguousarray(raw, dtype=np.complex64)
    if raw.dtype.kind in "fiu" and raw.ndim >= 1 and raw.shape[-1] == 2:
        pair = np.ascontiguousarray(raw, dtype=np.float32)
        return np.ascontiguousarray(pair.view(np.complex64)[..., 0])
    raise ValueError(
        f"kspace of dtype {raw.dtype} and shape {raw.shape} is neither complex nor real "
        "with a trailing real/imaginary axis of 2"
    )


def parse_m4raw_file_id(file_id: str) -> tuple[str, str, str]:
    """``(subject, contrast, repetition)`` of ``<patient>_<contrast><NN>``; empty when it does not parse."""
    group = file_id if len(file_id) < _REPETITION_DIGITS + 1 else file_id[:-_REPETITION_DIGITS]
    repetition = file_id[-_REPETITION_DIGITS:] if group != file_id else ""
    if not repetition.isdigit():
        return file_id, "", ""
    subject, _, contrast = group.rpartition("_")
    if not subject:
        return group, "", repetition
    return subject, contrast, repetition


def group_split(src_dir: str | Path) -> dict[tuple[str, str], list[Path]]:
    """``(subject, contrast)`` -> repetitions in order, reading names only; writes nothing.

    A file whose name does not parse, or that is itself an average, raises. Walking the directory
    is host work.
    """
    src_dir = Path(src_dir)
    files = sorted(src_dir.glob("*.h5"))
    if not files:
        raise FileNotFoundError(f"No .h5 files directly in {src_dir}")
    groups: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for path in files:
        subject, contrast, repetition = parse_m4raw_file_id(path.stem)
        if not contrast:
            raise ValueError(f"{path.name} is not <subject>_<contrast><NN>.h5")
        if repetition == NEX_AVERAGE_REPETITION:
            raise ValueError(f"{path.name} is already an average; pass the acquired split")
        groups[(subject, contrast)].append(path)
    return dict(groups)


def _on(device: Any, arrays: list[np.ndarray]) -> list[Any]:
    kind = str(getattr(device, "type", device)).split(":")[0]
    if kind == "cpu":
        return arrays
    import torch

    return [torch.from_numpy(a).to(device) for a in arrays]


def _host(a: Any) -> np.ndarray:
    return a if isinstance(a, np.ndarray) else a.cpu().numpy()


def _copy_kspace(source: Path, dest: Path, kspace: np.ndarray, attrs: dict[str, Any]) -> None:
    """``write_kspace_copy``: ``kspace`` replaced and stored one gzip-1 shuffled chunk per slice."""
    members = _native.hdf5_members(str(source), "/")
    dropped = [n for n, *_ in members if n.startswith("reconstruction_")]
    original = next(d for n, _, _, d in members if n == "kspace")
    data = kspace
    if not np.issubdtype(original, np.complexfloating):
        data = np.stack([data.real, data.imag], axis=-1)
    data = np.ascontiguousarray(data.astype(original))
    dest.parent.mkdir(parents=True, exist_ok=True)
    _native.rewrite_h5(
        str(source), str(dest),
        replace={"kspace": data}, drop_prefix="reconstruction_",
        attrs={**attrs, "dropped_kspace_derived_datasets": dropped},
        compression="gzip", compression_opts=1, shuffle=True, chunks={"kspace": (1, *data.shape[1:])},
    )  # fmt: skip


def average_group(paths: Sequence[Path], dest: Path, *, device: Any) -> dict[str, Any]:
    """Write the registered phase-aligned mean of ``paths`` (one group, in repetition order)."""
    paths = [Path(p) for p in paths]
    reps = [read_kspace(p) for p in paths]
    shapes = {tuple(r.shape) for r in reps}
    if len(shapes) > 1:
        return {"status": f"refused: repetitions on different grids {sorted(shapes)}"}
    got = average_reps(_on(device, reps), registration=AVERAGE_REGISTRATION)
    slices, upsample = _native.nex_estimator()
    names = [p.name for p in paths]
    _copy_kspace(
        paths[0],
        Path(dest),
        _host(got.kspace),
        {
            "nex_average_mode": AVERAGE_MODE,
            "nex_average_count": len(paths),
            "nex_average_sources": names,
            "nex_phase_anchor": names[0],
            NEX_REGISTRATION_ATTR: AVERAGE_REGISTRATION,
            "nex_registration_anchor": names[0],
            "nex_registration_shifts": got.shifts,
            "nex_registration_window": np.asarray(got.window),
            "nex_registration_slices": slices,
            "nex_registration_upsample": upsample,
        },
    )
    return {"status": "averaged", "shifts": got.shifts.tolist()}


def average_split(src_dir: str | Path, dst_dir: str | Path, *, device: Any) -> list[dict[str, Any]]:
    """Mirror ``src_dir`` into ``dst_dir`` with one averaged file per ``(subject, contrast)``.

    Returns one record per group; ``group_split`` decides what may be averaged.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    groups = group_split(src_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    if any(dst_dir.iterdir()):
        raise FileExistsError(f"{dst_dir} is not empty; refusing to mix two averagings")
    records = []
    for (subject, contrast), paths in sorted(groups.items()):
        name = f"{subject}_{contrast}{NEX_AVERAGE_REPETITION}.h5"
        record = {
            "subject": subject,
            "contrast": contrast,
            "file": name,
            "sources": [p.name for p in paths],
        }
        record.update(average_group(paths, dst_dir / name, device=device))
        records.append(record)
    return records
