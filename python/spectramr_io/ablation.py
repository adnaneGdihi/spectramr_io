"""Ablation under thermometry: a needle in the maps, its heat, and the temperature that a scan of it shows. SIMULATED.

:class:`Needle` is a source of ``tissue_heating.heat`` and an implant of ``metal_implant``, so that the metal takes away the signal and bends the field at
the place it heats. :func:`acquire_thermometry` plays a gradient echo at each time of a ``Heating`` and :func:`temperature_change` turns the images into degrees by the
solver ``prf_temperature``. The first time is the reference. The maps stand still during each image.

Not modelled: current and antenna patterns (the heat falls off as a Gaussian from the active tip), water cooling of the shaft, motion.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io.implant_shapes import Implant, Rod
from spectramr_io.metal_implant import with_implant
from spectramr_io.tissue_heating import SHIFT_PPM, Heating, heated
from spectramr_io.tissue_maps import Slab, TissueMaps, fat_cells

__all__ = ["Needle", "Thermometry", "acquire_thermometry", "temperature_change"]

Point = tuple[float, float, float]


@dataclass(frozen=True)
class Needle:
    """From ``entry_mm`` to ``tip_mm`` ``(x, y, z)`` of the patient, ``radius_mm`` thick and of ``metal``. Its last ``active_mm`` heat with ``watts`` from
    ``on_s[0]`` to ``on_s[1]``, by a Gaussian of ``reach_mm`` in the distance from the metal (an ASSUMPTION)."""

    tip_mm: Point
    entry_mm: Point
    watts: float
    on_s: tuple[float, float]
    active_mm: float = 20.0
    radius_mm: float = 0.8
    reach_mm: float = 3.0
    metal: str = "titanium"

    def __post_init__(self) -> None:
        length = math.dist(self.tip_mm, self.entry_mm)
        if not (0 < self.active_mm <= length and self.radius_mm > 0 and self.reach_mm > 0):
            raise ValueError(f"ablation: a needle needs a size, and active_mm within it: {self}")
        if not (self.watts >= 0 and 0 <= self.on_s[0] < self.on_s[1]):
            raise ValueError(f"ablation: a needle needs watts >= 0 and a time: {self}")

    @property
    def implant(self) -> Implant:
        """What ``metal_implant.with_implant`` takes."""
        return Implant("needle", (Rod(self.metal, self.tip_mm, self.entry_mm, self.radius_mm),))

    def power(self, where: Any) -> Any:
        """W/ml at ``(3, ...)`` mm: ``watts`` spread over all of space."""
        share = self.active_mm / math.dist(self.tip_mm, self.entry_mm)
        end = tuple(t + share * (e - t) for t, e in zip(self.tip_mm, self.entry_mm, strict=True))
        a, s, length = self.radius_mm, self.reach_mm, self.active_mm
        active = Rod(self.metal, self.tip_mm, (end[0], end[1], end[2]), a)
        # Around the shaft and, as shells of a rounded rod, beyond its two ends.
        half = math.sqrt(math.pi / 2) * s
        shaft = math.pi * a * a * length + 2 * math.pi * length * (a * half + s * s)
        ends = 2 * math.pi * a * a * half + 2 * math.pi * math.pi * a * s * s + 4 * math.pi * s * s * half  # fmt: skip
        distance = active.distance(where).clamp_min(0)
        return self.watts / ((shaft + ends) * 1e-3) * (-0.5 * (distance / s) ** 2).exp()

    def placed(self, maps: Any, **options: Any) -> Any:
        """The maps with the needle in them; ``options`` go to ``with_implant``. One thinner than a cell may hold the centre of none: it then bends the
        field and leaves the signal."""
        return with_implant(maps, self.implant, **options).maps


@dataclass(frozen=True)
class Thermometry:
    """``kspace`` complex64 ``(time, coil, ny, nx)``. ``change_c`` ``(time, ny, nx)`` is the truth: the mean rise of the water of each voxel since
    the first time, weighted by its density, and ``water`` its share of the voxel."""

    kspace: Any
    change_c: Any
    water: Any
    te_ms: float
    field_t: float
    record: dict
    simulated: bool = True


def acquire_thermometry(
    seq: Any, maps: TissueMaps, scanner: Any, heating: Heating, *, matrix: tuple[int, int], noise_seed: int | None,
    drift_hz: Sequence[float] | None = None, **options: Any,
) -> Thermometry:  # fmt: skip
    """Play ``seq``, a Cartesian gradient echo, at each time of ``heating``. ``drift_hz`` is the offset of the static field at each. ``options`` go to ``play``."""
    import torch
    from torch.nn import functional as F

    from spectramr_io import _native
    from spectramr_io.scanner_twin import play

    if not isinstance(maps, TissueMaps) or isinstance(maps, Slab):
        raise ValueError("ablation: thermometry takes the TissueMaps of one slice")
    n = len(heating.times_s)
    drift = [0.0] * n if drift_hz is None else [float(v) for v in drift_hz]
    if len(drift) != n:
        raise ValueError(f"ablation: {len(drift)} values of drift_hz for {n} times")
    out = []
    for i, offset in enumerate(drift):
        seed = None if noise_seed is None else _native.derive_seed(int(noise_seed), "ablation", [i])
        there = scanner if offset == 0 else replace(scanner, b0_hz=scanner.b0_hz + offset)
        played = play(
            seq, heated(maps, heating, i), there, matrix=matrix, noise_seed=seed, **options
        )
        out.append(played.signal.unflatten(1, (matrix[0], -1)))
    kspace = torch.stack(out)
    if kspace.shape[-1] != matrix[1]:
        raise ValueError(f"ablation: readouts of {kspace.shape[-1]} samples are not {matrix[1]}")
    weight = torch.where(fat_cells(maps), 0.0, maps.pd)
    pool = lambda t: F.avg_pool2d(t[:, None], maps.oversample)[:, 0]  # noqa: E731
    water = pool(weight[None])
    rise = heating.temperature_c - heating.temperature_c[:1]
    change = pool(rise * weight) / torch.where(water > 0, water, 1.0)
    share = (water / pool(maps.pd[None]).clamp_min(1e-12))[0]
    te = 1e3 * seq.timeline()[0].te_s
    record = {"heating": heating.record, "drift_hz": drift, "patient": maps.record}
    return Thermometry(kspace, change, share, te, float(maps.field_t), record)


def temperature_change(
    scan: Thermometry, *, unheated: Any = None, order: int = 1
) -> Any:  # fmt: skip
    """Degrees ``(time, ny, nx)`` since the first image. ``unheated`` ``(ny, nx)`` marks tissue that stayed at rest: the drift of the field is fitted there as a
    polynomial of ``order`` and taken off (``thermometry.correct_drift``)."""
    import torch

    from spectramr_io.solvers import solve
    from spectramr_io.thermometry import correct_drift

    k = torch.fft.ifftshift(scan.kspace, dim=(-2, -1))
    image = torch.fft.fftshift(torch.fft.ifft2(k), dim=(-2, -1))
    # The twin's signal turns as exp(-2 pi i f t), as its gradients do; the solver takes the other sign.
    out = solve("prf_temperature", image, te=scan.te_ms, b0=scan.field_t, alpha=-SHIFT_PPM)
    change = out.outputs["temperature"]
    return change if unheated is None else correct_drift(change, unheated, order=order)
