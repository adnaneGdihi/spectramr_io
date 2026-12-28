"""Fluorine-19: cells that carry a perfluorocarbon, counted against a tube of known content. SIMULATED.

Nothing in a patient has fluorine that a scan sees, so an image shows the labelled cells and the tube alone. :func:`acquire_fluorine` images both and
:func:`count_cells` turns the signal of a region into a number of cells. About 1e5 cells in a voxel are the limit at 3 T, and the label falls by half
in a day (doi:10.1002/mrm.25454). ASSUMPTIONS: fluorine per cell, T1 and T2 of the label, one line, and that the tube relaxes as the cells do. Not modelled: anaesthetic gases, oxygen that shortens T1, cells
that die and leave their label.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

from spectramr_io.nuclei import FLUORINE, WATER_PROTONS_MM
from spectramr_io.tissue_maps import Slab, TissueMaps

__all__ = ["CellDepot", "FluorineScan", "ReferenceTube", "acquire_fluorine", "count_cells"]

_AVOGADRO = 6.02214076e23
_DETECTED = "10.1002/mrm.25454"
#: Hours in which half of the label is lost, of the same study.
HALF_LIFE_H = 24.0


@dataclass(frozen=True)
class _Disc:
    centre_mm: tuple[float, float]
    radius_mm: float

    def inside(self, where: Any) -> Any:
        """Bool cells within the disc, through the whole slice."""
        return (where[0] - self.centre_mm[0]).hypot(where[1] - self.centre_mm[1]) <= self.radius_mm


@dataclass(frozen=True)
class CellDepot(_Disc):
    """``cells_per_ml`` labelled cells in a disc of ``radius_mm`` about ``centre_mm`` ``(x, y)``, ``hours`` after ``spins_per_cell`` atoms of fluorine were
    given to each."""

    cells_per_ml: float
    spins_per_cell: float = 5e12
    hours: float = 0.0

    def __post_init__(self) -> None:
        if not (self.radius_mm > 0 and min(self.cells_per_ml, self.spins_per_cell) > 0 and self.hours >= 0):  # fmt: skip
            raise ValueError(f"fluorine: a depot needs a size, cells, a label and hours >= 0: {self}")  # fmt: skip

    def concentration_mm(self) -> float:
        left = 0.5 ** (self.hours / HALF_LIFE_H)
        return self.cells_per_ml * 1e3 * self.spins_per_cell * left / _AVOGADRO * 1e3


@dataclass(frozen=True)
class ReferenceTube(_Disc):
    """A tube through the slice with ``fluorine_mm`` mmol of fluorine per litre."""

    fluorine_mm: float

    def __post_init__(self) -> None:
        if not (self.radius_mm > 0 and self.fluorine_mm > 0):
            raise ValueError(f"fluorine: a tube needs a size and a content: {self}")

    def concentration_mm(self) -> float:
        return self.fluorine_mm


@dataclass(frozen=True)
class FluorineScan:
    """``kspace`` complex64 ``(coil, ny, nx)``, the mean of the averages; ``coil_maps`` on the image grid; ``fluorine_mm`` ``(ny, nx)`` the truth of each
    voxel and ``cells`` the true number of each depot in the slice."""

    kspace: Any
    coil_maps: Any
    fluorine_mm: Any
    cells: tuple[float, ...]
    voxel_ml: float
    record: dict
    simulated: bool = True


def acquire_fluorine(
    seq: Any, maps: TissueMaps, scanner: Any, depots: Sequence[CellDepot], tube: ReferenceTube, *,
    matrix: tuple[int, int], noise_seed: int | None, averages: int = 1, t1_ms: float = 400.0, t2_ms: float = 100.0,
) -> FluorineScan:  # fmt: skip
    """Play ``seq``, a Cartesian gradient echo of ``FLUORINE.limits()``, ``averages`` times. ``maps`` are the proton maps of the slice, which give the field
    and the grid. A tube in the patient is refused; a depot is not."""
    import torch
    from torch.nn import functional as F

    from spectramr_io.scanner_twin import object_coils, play
    from spectramr_io.spectroscopy_engine import cell_positions

    if not isinstance(maps, TissueMaps) or isinstance(maps, Slab) or "nucleus" in maps.record:
        raise ValueError("fluorine: needs the proton TissueMaps of one slice")
    if averages < 1 or not (t1_ms > 0 and t2_ms > 0):
        raise ValueError("fluorine: averages, t1_ms and t2_ms must be positive")
    where = cell_positions(maps)
    if bool((tube.inside(where) & (maps.pd > 0)).any()):
        raise ValueError("fluorine: the reference tube lies in the patient; move it")
    size = maps.fov_mm[0] * maps.fov_mm[1] * maps.slice_mm * 1e-3
    held = torch.zeros_like(maps.pd)
    cells = []
    for d in (*depots, tube):
        inside = d.inside(where)
        if not bool(inside.any()):
            raise ValueError(f"fluorine: no cell of the maps lies in {d}")
        held = held + torch.where(inside, d.concentration_mm(), 0.0)
        if isinstance(d, CellDepot):
            cells.append(float(inside.float().mean()) * size * d.cells_per_ml)
    one = torch.ones_like(maps.pd)
    clean = replace(maps, adc=0 * one, adc_known=False, r2_prime=None, flow=None)
    body = FLUORINE.maps(clean, held / WATER_PROTONS_MM, t1_ms=t1_ms * one, t2_ms=t2_ms * one, ppm=0 * one)  # fmt: skip
    seen = replace(FLUORINE.scanner(scanner), snr0=scanner.snr0 * math.sqrt(averages))
    played = play(seq, body, seen, matrix=matrix, noise_seed=noise_seed)
    coils = object_coils(scanner, maps, matrix)
    pool = lambda t: F.avg_pool2d(t, maps.pd.shape[0] // matrix[0])  # noqa: E731
    record = {
        "simulated": "SIMULATED", "averages": averages, "t1_ms": t1_ms, "t2_ms": t2_ms, "loss_doi": _DETECTED,
        "depots": [asdict(d) for d in depots], "tube": asdict(tube), "patient": maps.record,
    }  # fmt: skip
    return FluorineScan(
        played.signal.unflatten(-1, (matrix[0], -1)), torch.complex(pool(coils.real), pool(coils.imag)),
        pool(held[None])[0], tuple(cells), size / (matrix[0] * matrix[1]), record,
    )  # fmt: skip


def count_cells(
    scan: FluorineScan, region: Any, tube: Any, *, tube_mm: float, spins_per_cell: float, hours: float = 0.0
) -> dict[str, float]:  # fmt: skip
    """The ``cells`` in ``region`` and their ``error`` (one standard deviation of the noise), from the summed signal of ``region`` over that of ``tube``, both bool ``(ny, nx)`` and wide enough to
    hold the blur of the image. ``tube_mm`` is the fluorine that a voxel of the tube region holds on the mean."""
    import torch

    k = torch.fft.ifftshift(scan.kspace, dim=(-2, -1))
    image = torch.fft.fftshift(torch.fft.ifft2(k), dim=(-2, -1))
    c = scan.coil_maps
    # With known coils the noise stays of mean zero, which a magnitude does not.
    flat = ((image * c.conj()).sum(0) / c.abs().square().sum(0)).real
    rest = ~(region | tube) & (scan.fluorine_mm == 0)
    seen, known, noise = torch.stack([flat[region].sum(), flat[tube].mean(), flat[rest].std()]).tolist()  # fmt: skip
    label = 0.5 ** (hours / HALF_LIFE_H) * spins_per_cell / _AVOGADRO * 1e3
    scale = scan.voxel_ml * 1e-3 / label * tube_mm / known
    return {"cells": seen * scale, "error": noise * math.sqrt(int(region.sum())) * abs(scale)}
