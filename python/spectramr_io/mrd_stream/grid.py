"""Cartesian k-space grids from streamed acquisitions, and images that carry their geometry back."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from spectramr_io._native import ismrmrd_header
from spectramr_io.mrd_stream import messages as m

# Flag numbers of the non-imaging categories, as in core/ismrmrd_flags.rs (a test compares them).
SKIPPED_FLAGS = (19, 20, 23, 24, 26, 27, 28, 29, 30, 31)
CALIBRATION, CALIBRATION_AND_IMAGING, REVERSED = 20, 21, 22
COMPRESSED_FLAGS = (53, 54, 55, 56)
COUNTERS = ("slice", "contrast", "phase", "repetition", "set", "average")


@dataclass
class Grid:
    """``kspace`` ``(coil, ky, kx)`` complex64 on the encoded matrix, zero where not sampled.
    ``sampled`` ``(ky, kx)`` marks the samples, ``head`` is the first acquisition of the grid and
    ``counters`` its values of ``COUNTERS``."""

    kspace: np.ndarray
    sampled: np.ndarray
    head: np.ndarray
    counters: tuple[int, ...]
    recon_matrix: tuple[int, int]
    fov_mm: tuple[float, float, float]


def _has(flags: int, number: int) -> bool:
    return bool(flags >> (number - 1) & 1)


def is_imaging(head: np.ndarray) -> bool:
    flags = int(head["flags"])
    return not any(
        _has(flags, f) and not (f == CALIBRATION and _has(flags, CALIBRATION_AND_IMAGING))
        for f in SKIPPED_FLAGS
    )


def _need(fields: dict, name: str) -> object:
    if fields.get(name) is None:
        raise ValueError(f"the MRD header has no {name}")
    return fields[name]


def cartesian_grids(
    header_xml: str, messages: Iterable[m.Message], max_bytes: int = 1 << 31
) -> list[Grid]:
    """One 2-D grid per combination of ``COUNTERS``, in order of those, from the data messages of
    a session. Waveforms, texts and non-imaging readouts are left out; images raise. Reversed or compressed readouts, a non-Cartesian trajectory, a 3-D encoding, a line
    given twice and a line outside the matrix raise. ``max_bytes`` bounds the grids together."""
    fields = ismrmrd_header(header_xml)
    trajectory = fields.get("trajectory")
    if trajectory not in (None, "cartesian"):
        raise ValueError(f"cartesian_grids: the trajectory is {trajectory!r}")
    nx, ny, nz = _need(fields, "encoded_matrix")
    if nz != 1 or min(nx, ny) < 1:
        raise ValueError(f"cartesian_grids: encoded matrix {(nx, ny, nz)} is not a 2-D matrix")
    rx, ry, _ = _need(fields, "recon_matrix")
    limits = fields.get("encoding_limits") or {}
    center = limits.get("kspace_encoding_step_1", (None, None, None))[2]
    if center is None:
        raise ValueError("the MRD header has no kspace_encoding_step_1 centre")
    fov = _need(fields, "recon_fov_mm")
    grids: dict[tuple, Grid] = {}
    used = 0
    for i, acq in enumerate(messages):
        if isinstance(acq, (m.Waveform, m.Text)):
            continue
        if not isinstance(acq, m.Acquisition):
            raise ValueError(f"cartesian_grids: message {i} is a {type(acq).__name__}")
        h = acq.head
        if not is_imaging(h):
            continue
        flags = int(h["flags"])
        if _has(flags, REVERSED) or any(_has(flags, f) for f in COMPRESSED_FLAGS):
            raise ValueError(f"acquisition {i}: reversed or compressed readouts are not gridded")
        if int(h["encoding_space_ref"]) != 0 or int(h["idx"]["kspace_encode_step_2"]) != 0:
            raise ValueError(f"acquisition {i}: only the first encoding space, in 2-D, is gridded")
        key = tuple(int(h["idx"][c]) for c in COUNTERS)
        nc = acq.data.shape[0]
        grid = grids.get(key)
        if grid is None:
            used += 8 * nc * ny * nx
            if used > max_bytes:
                raise ValueError(f"cartesian_grids: the grids exceed {max_bytes} bytes")
            grid = grids[key] = Grid(
                np.zeros((nc, ny, nx), np.complex64),
                np.zeros((ny, nx), bool),
                h.copy(),
                key,
                (ry, rx),
                (float(fov[0]), float(fov[1]), float(fov[2])),
            )
        if grid.kspace.shape[0] != nc:
            raise ValueError(f"acquisition {i}: {nc} channels, earlier {grid.kspace.shape[0]}")
        pre, post = int(h["discard_pre"]), int(h["discard_post"])
        if pre + post >= acq.data.shape[1]:
            raise ValueError(f"acquisition {i}: discards {pre}+{post} leave no sample")
        samples = acq.data[:, pre : acq.data.shape[1] - post]
        start = nx // 2 - int(h["center_sample"]) + pre
        row = int(h["idx"]["kspace_encode_step_1"]) - center + ny // 2
        n = samples.shape[1]
        if not (start >= 0 and start + n <= nx and 0 <= row < ny):
            raise ValueError(f"acquisition {i}: row {row}, samples {start}+{n} leave {ny}x{nx}")
        if grid.sampled[row, start : start + n].any():
            raise ValueError(f"acquisition {i}: line {row} of grid {key} is given twice")
        grid.kspace[:, row, start : start + n] = samples
        grid.sampled[row, start : start + n] = True
    return [grids[k] for k in sorted(grids)]


def crop_to_recon(data: np.ndarray, grid: Grid) -> np.ndarray:
    """The central ``grid.recon_matrix`` of the last two axes, which removes oversampling."""
    (ry, rx), (ny, nx) = grid.recon_matrix, data.shape[-2:]
    if not (0 < ry <= ny and 0 < rx <= nx):
        raise ValueError(f"crop_to_recon: {(ry, rx)} does not lie inside {(ny, nx)}")
    y, x = ny // 2 - ry // 2, nx // 2 - rx // 2
    return data[..., y : y + ry, x : x + rx]


def image_like(data: np.ndarray, grid: Grid, attributes: str = "", **fields: object) -> m.Image:
    """An image of ``data`` with the position, orientation, counters, time stamps and
    reconstructed field of view of ``grid``. ``data`` must be on the reconstructed matrix."""
    if tuple(np.shape(data)[-2:]) != grid.recon_matrix:
        raise ValueError(
            f"image_like: image {np.shape(data)[-2:]} is not the recon matrix {grid.recon_matrix}"
        )
    head = grid.head
    copied = {
        name: head[name]
        for name in ("measurement_uid", "position", "read_dir", "phase_dir", "slice_dir",
                     "patient_table_position", "acquisition_time_stamp", "physiology_time_stamp")
    }  # fmt: skip
    copied.update(zip(COUNTERS, grid.counters, strict=True))
    copied["field_of_view"] = grid.fov_mm
    return m.image(data, attributes, **(copied | fields))


__all__ = ["Grid", "cartesian_grids", "image_like", "is_imaging"]
