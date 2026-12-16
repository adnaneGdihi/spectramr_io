"""M4Raw NEX averaging: the registered phase-aligned mean of a repetition group, and its files.

``average_reps`` is ``_average_reps(reps, "phase_aligned_mean", shifts=group_shifts(...))`` of the
owner: the shifts of every repetition against the first are estimated on the central window, each
later repetition is translated onto the first, then every repetition is phase-aligned onto the
first and averaged. ``average_group``, ``average_split`` and ``group_split`` are
``nex_averaging``'s, writing ``<subject>_<contrast>00.h5`` with the ``nex_*`` attributes; the
walker and the file-name parser run in Rust.

* The tensor's device picks the backend: numpy arrays and CPU tensors run the host code (complex64
  or complex128), CUDA tensors the device code (complex64; complex128 raises). Neither falls back
  to the other; ``NexAverage.backend`` stamps which ran.
* On CUDA the ``n x 2`` shifts come back to the host (one small download that synchronises the
  stream): the file stamps them. Reading a file and writing the average are host work, so
  ``average_group`` copies the repetitions to ``device`` and the average back; ``device`` has no
  default, so a run names where it runs.
* ``registration`` is ``"translation"`` or ``"none"`` (average as acquired, zero shifts); anything
  else raises. Files are always registered by translation, as the owner writes them.
* ``average_reps`` also takes the rest of ``_average_reps``: ``mode`` (``complex_mean``,
  ``phase_aligned_mean`` or ``rep_pair``), ``exclude_index`` (the input repetition: left out of
  the combination and the phase anchor), ``pair_position`` (``rep_pair``) and ``shifts`` (the
  store's ``(n, 2)``, which replace the estimate). An ``exclude_index`` outside the group or a
  non-finite shift raises where the owner averages everything, or propagates NaN.
* ``threads`` splits the work by ``(slice, coil)`` plane on the host and is refused on CUDA by
  ``dispatch``. ``average_group`` and ``average_split`` read the files, rewrite them and (for
  the split) run groups on ``threads`` too; those are host file I/O, so there ``threads`` is
  honoured whatever ``device`` is, and the CUDA average itself gets ``None``.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from spectramr_io import _native, op_entries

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


@dataclass(frozen=True)
class NexAverage:
    """An average and what it was registered with (for provenance)."""

    kspace: Any
    shifts: np.ndarray
    window: tuple[int, int] | None  # None: the shifts were supplied, none were estimated
    backend: str
    registration: str


def _wrap(info: dict, kspace: Any, registration: str) -> NexAverage:
    shifts = np.asarray(info["shifts"], dtype=np.float64).reshape(-1, 2)
    window = None if info["window"] is None else tuple(info["window"])
    return NexAverage(kspace, shifts, window, info["backend"], registration)


def _index(name: str, v: Any) -> int | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {v!r}")
    return int(v)


def _shifts(shifts: Any, n: int) -> list[tuple[float, float]] | None:
    if shifts is None:
        return None
    arr = np.asarray(shifts, dtype=np.float64)
    if arr.shape != (n, 2):
        raise ValueError(f"[M4Raw] {n} repetitions but shifts of shape {arr.shape}, need ({n}, 2).")
    return [(float(y), float(x)) for y, x in arr]


def average_reps(
    reps: Sequence[Any],
    *,
    registration: str | None = None,
    shifts: Any = None,
    exclude_index: int | None = None,
    mode: str = AVERAGE_MODE,
    pair_position: int = 0,
    threads: int | None = None,
) -> NexAverage:
    """``_average_reps`` of ``reps``, each ``(S, C, H, W)`` complex, on their device.

    ``registration`` defaults to ``"translation"`` (the shifts are estimated on the central window)
    and to ``"supplied"`` when ``shifts`` are given; passing both raises.
    """
    reps = list(reps)
    if not reps:
        raise ValueError("[M4Raw] _average_reps received no repetitions to average.")
    if shifts is not None and registration is not None:
        raise ValueError("shifts replace the estimate: pass registration=None with shifts")
    given = _shifts(shifts, len(reps))
    reg = (
        ("none" if given is not None else AVERAGE_REGISTRATION)
        if registration is None
        else registration
    )
    label = "supplied" if given is not None else reg
    knobs = {
        "shifts": given, "exclude_index": _index("exclude_index", exclude_index),
        "mode": mode, "pair_position": _index("pair_position", pair_position),
    }  # fmt: skip
    if all(isinstance(r, np.ndarray) for r in reps):
        info = op_entries.nex_numpy(reps, reg, threads, **knobs)
        return _wrap(info, info.pop("kspace"), label)
    import torch

    if not all(isinstance(r, torch.Tensor) for r in reps):
        raise TypeError("repetitions must all be numpy arrays or all be torch tensors")
    from spectramr_io import dispatch

    info, kspace = dispatch.op(
        "nex_average", *(r.detach().contiguous() for r in reps),
        registration=reg, threads=threads, **knobs,
    )  # fmt: skip
    return _wrap(info, kspace, label)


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
    return _native.m4raw_parse_file_id(file_id)


def group_split(src_dir: str | Path) -> dict[tuple[str, str], list[Path]]:
    """``(subject, contrast)`` -> repetitions in order, reading names only; writes nothing.

    Groups come in the order their first file sorts by name, each ascending by parsed repetition
    (never by size or listing order). A file whose name does not parse, or that is itself an
    average, raises.
    """
    src_dir = Path(src_dir)
    return {
        (subject, contrast): [src_dir / name for name in names]
        for subject, contrast, names in _native.m4raw_group_split(str(src_dir))
    }


def _on(device: Any, arrays: list[np.ndarray]) -> list[Any]:
    kind = str(getattr(device, "type", device)).split(":")[0]
    if kind == "cpu":
        return arrays
    import torch

    return [torch.from_numpy(a).to(device) for a in arrays]


def _host(a: Any) -> np.ndarray:
    return a if isinstance(a, np.ndarray) else a.cpu().numpy()


def _file_threads(threads: int | None) -> int:
    """``threads`` of the file layer: a positive int, or the library's thread count when ``None``."""
    if threads is None:
        return _native.num_threads()
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")
    return threads


def _map(fn: Any, items: Sequence[Any], workers: int) -> list[Any]:
    """``fn`` over ``items`` in order on up to ``workers`` threads (the native calls release the GIL)."""
    if workers <= 1 or len(items) <= 1:
        return [fn(i) for i in items]
    with ThreadPoolExecutor(min(workers, len(items))) as pool:
        return list(pool.map(fn, items))


def _copy_kspace(
    source: Path, dest: Path, kspace: np.ndarray, attrs: dict[str, Any], threads: int = 1
) -> None:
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
        threads=threads,
    )  # fmt: skip


def average_group(
    paths: Sequence[Path], dest: Path, *, device: Any, threads: int | None = None
) -> dict[str, Any]:
    """Write the registered phase-aligned mean of ``paths`` (one group, in repetition order).

    ``threads`` reads the files side by side, splits the host average by plane and compresses the
    rewrite's chunks; on CUDA only the file I/O uses it.
    """
    workers = _file_threads(threads)
    host = str(getattr(device, "type", device)).split(":")[0] == "cpu"
    paths = [Path(p) for p in paths]
    reps = _map(read_kspace, paths, workers)
    shapes = {tuple(r.shape) for r in reps}
    if len(shapes) > 1:
        return {"status": f"refused: repetitions on different grids {sorted(shapes)}"}
    got = average_reps(
        _on(device, reps), registration=AVERAGE_REGISTRATION, threads=workers if host else None
    )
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
        workers,
    )
    return {"status": "averaged", "shifts": got.shifts.tolist()}


def average_split(
    src_dir: str | Path, dst_dir: str | Path, *, device: Any, threads: int | None = None
) -> list[dict[str, Any]]:
    """Mirror ``src_dir`` into ``dst_dir`` with one averaged file per ``(subject, contrast)``.

    Returns one record per group; ``group_split`` decides what may be averaged. On the host the
    groups run side by side on ``threads`` (each on its share of them); on CUDA they run in turn,
    one device, and ``threads`` goes to each group's file reads and rewrite.
    """
    workers = _file_threads(threads)
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    groups = sorted(group_split(src_dir).items())
    dst_dir.mkdir(parents=True, exist_ok=True)
    if any(dst_dir.iterdir()):
        raise FileExistsError(f"{dst_dir} is not empty; refusing to mix two averagings")
    host = str(getattr(device, "type", device)).split(":")[0] == "cpu"
    outer = min(workers, len(groups)) if host else 1
    inner = max(1, workers // max(outer, 1))

    def one(item: tuple[tuple[str, str], list[Path]]) -> dict[str, Any]:
        (subject, contrast), paths = item
        name = f"{subject}_{contrast}{NEX_AVERAGE_REPETITION}.h5"
        record = {
            "subject": subject,
            "contrast": contrast,
            "file": name,
            "sources": [p.name for p in paths],
        }
        record.update(average_group(paths, dst_dir / name, device=device, threads=inner))
        return record

    return _map(one, groups, outer)
