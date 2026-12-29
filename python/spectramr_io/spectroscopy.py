r"""Spectra of a patient: one voxel or an image of them, for protons (PRESS) and phosphorus. SIMULATED.

:func:`single_voxel` and :func:`spectroscopic_image` sum the free induction decays of every object cell,

.. math:: s_c(\mathbf k, t) = \sum_{\mathbf r} C_c(\mathbf r)\, e^{-2\pi i \mathbf k\cdot\mathbf r}\, e^{2\pi i \Delta f(\mathbf r) t}
          \sum_m a_m(\mathbf r)\, s_m(t)\, e^{-(TE + t) / T_{2,m}} ,

with the field :math:`\Delta f` of the maps and of the scanner, so lines are as wide as the field in the voxel makes them. A sequence
object (:class:`Press`, or ``phosphorus.PulseAcquire``) says which lines a molecule has and how much a repetition time leaves.
Water is the water of the maps, held back to ``water_residual``; fat is one line at the shift of the maps.
Amounts are relative to the protons of pure water, so the water signal of the same scan is the concentration reference.

Macromolecules are off by default (``Press(macromolecules=True)``).

Not modelled: the chemical-shift displacement of the voxel, the lines of fat other than its largest, eddy currents, motion, spoiling errors. ``b1_scale``
acts on each cell as on an uncoupled spin. RF pulses play no sequence file: ``play`` has no spectroscopy.

The sign of time is that of an NMR display, where a positive frequency is a rising phase. In ``play`` it is a falling one, as
a proton precesses: compare the two by the conjugate of the decay of a voxel, not of k-space, which both encode alike.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from spectramr_io.image_grid import centred_image
from spectramr_io.macromolecules import SPREAD_HZ_PER_T, T1_MS, T2_MS, broad_lines, broad_note
from spectramr_io.metabolites import Metabolite, tissue_metabolites
from spectramr_io.nuclei import WATER_PROTONS_MM
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.slice_layout import cell_positions
from spectramr_io.spectroscopy_engine import (
    Decays,
    Pool,
    Readout,
    acquire,
    whole_slices,
)
from spectramr_io.spin_systems import SPINS, WATER_PPM, SpinSystem, press_lines
from spectramr_io.tissue_maps import Slab, TissueMaps, whole_thickness

__all__ = ["Press", "Spectra", "basis", "single_voxel", "spectroscopic_image"]


def _exp(x: Any) -> Any:
    return math.exp(x) if isinstance(x, float) else x.exp()


@dataclass(frozen=True)
class Press(Readout):
    """Point-resolved spectroscopy with ideal pulses and echo time ``te1_ms + te2_ms``. ``water_residual`` is the share of
    the water that its suppression leaves: 1 takes a water reference, with the metabolites on it."""

    te1_ms: float = 15.0
    te2_ms: float = 20.0
    water_residual: float = 0.0

    #: Adds the broad lines of ``macromolecules`` to brain tissue.
    macromolecules: bool = field(default=False, kw_only=True)

    zero_ppm = WATER_PPM

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (self.te1_ms > 0 and self.te2_ms > 0) or self.te_ms >= self.tr_ms:
            raise ValueError(
                "spectroscopy: te1_ms and te2_ms must be positive and end before tr_ms"
            )
        if not 0 <= self.water_residual <= 1:
            raise ValueError(
                f"spectroscopy: water_residual must be in [0, 1], got {self.water_residual}"
            )

    @property
    def te_ms(self) -> float:
        return self.te1_ms + self.te2_ms

    def left(self, t1_ms: Any) -> Any:
        """The steady state before the excitation: both refocusing pulses invert what has recovered."""
        first, both = self.te1_ms / 2, self.te1_ms + self.te2_ms / 2
        e = lambda ms: _exp(-(self.tr_ms - ms) / t1_ms)  # noqa: E731
        return 1 - 2 * e(both) + 2 * e(first) - e(0.0)

    def lines(self, system: SpinSystem, f0_mhz: float) -> tuple[Any, Any]:
        """The lines of one spin system at the echo."""
        return press_lines(system, f0_mhz, self.te1_ms, self.te2_ms)

    def held(self, tissue: str, concentrations: Any) -> dict[str, Metabolite]:
        """The metabolites of ``tissue`` that this sequence takes in."""
        return tissue_metabolites(tissue, concentrations)

    def pools(self, tissue: str, f0_mhz: float, concentrations: Any) -> list[Pool]:
        out = []
        for name, m in self.held(tissue, concentrations).items():
            lines = [self.lines(s, f0_mhz) for s in SPINS[name]]
            hz, amount = (np.concatenate(x) for x in zip(*lines, strict=True))
            out.append(Pool(name, m.mm, m.t1_ms, m.t2_ms, (hz, amount)))
        if self.macromolecules:
            width = SPREAD_HZ_PER_T * f0_mhz / self.nucleus.gamma_mhz_t
            out += [
                Pool(name, mm, T1_MS, T2_MS, self.lines(line.system, f0_mhz), width)
                for name, (line, mm) in broad_lines(tissue).items()
            ]
        return out

    def flip(self, b1: Any) -> Any:
        """What pulses ``b1`` times too strong leave of the echo of an uncoupled spin."""
        half = math.pi / 2 * b1
        return half.sin() ** 5

    def note(self, tissue: str, f0_mhz: float, concentrations: Any) -> dict:
        note = {k: asdict(m) for k, m in self.held(tissue, concentrations).items()}
        return note | broad_note(tissue) if self.macromolecules else note


@dataclass(frozen=True)
class Spectra:
    """``signal`` complex64 on the maps' device: ``(coil, sample)`` of one voxel or ``(coil, ky, kx, sample)`` of an image, the mean over
    what was excited, water of CSF counting 1. ``t_s`` runs from the echo, ``truth`` holds the mean concentration in mM of each metabolite in the voxel(s)."""

    signal: Any
    t_s: Any
    f0_mhz: float
    noise_std: float
    truth: dict[str, Any]
    record: dict
    zero_ppm: float = WATER_PPM
    simulated: bool = True

    def image(self) -> Any:
        """The decays of the voxels of an image, ``(coil, ny, nx, sample)``, without a filter."""
        if self.signal.ndim != 4:
            raise ValueError("spectroscopy: this is one voxel; its signal is its image")
        return centred_image(self.signal, dims=(1, 2), norm="forward")

    def spectrum(self, signal: Any = None) -> tuple[Any, Any]:
        """``(ppm, spectrum)`` of ``signal`` (default: the scan's), the first sample at half weight; ppm grows."""
        import torch

        fid = (self.signal if signal is None else signal).clone()
        fid[..., 0] *= 0.5
        n, dt = fid.shape[-1], float(self.t_s[1] - self.t_s[0])
        hz = torch.fft.fftshift(torch.fft.fftfreq(n, dt, dtype=torch.float64))
        return self.zero_ppm + hz / self.f0_mhz, torch.fft.fftshift(
            torch.fft.fft(fid, dim=-1), dim=-1
        )


def _grid(maps: Any) -> tuple[TissueMaps, float]:
    """The first slice, and how thick all of them are together."""
    layers = whole_slices(maps)
    if isinstance(maps, Slab):
        return layers[0], whole_thickness(maps, "spectroscopy")
    return layers[0], sum(float(m.slice_mm) for m in layers)


def _spectra(d: Decays, sequence: Readout, signal: Any, truth: dict[str, Any]) -> Spectra:
    return Spectra(signal, d.t_s, d.f0_mhz, d.noise_std, truth, d.record, sequence.zero_ppm)


def single_voxel(
    maps: Any, scanner: ScannerCondition, sequence: Readout, *, centre_mm: tuple[float, float],
    size_mm: tuple[float, float], noise_seed: int | None, concentrations: Mapping | None = None,
) -> Spectra:  # fmt: skip
    """The spectrum of a box ``size_mm`` ``(y, x)`` about ``centre_mm``, as thick as ``maps`` (a slice, a Slab or the slices of a volume, all of them excited)."""
    import torch

    first, thick = _grid(maps)
    cell = [f / n for f, n in zip(first.fov_mm, first.pd.shape, strict=True)]
    if not all(s >= c for s, c in zip(size_mm, cell, strict=True)):
        raise ValueError(
            f"spectroscopy: size_mm {size_mm} is below a cell of the maps, {tuple(cell)}"
        )
    for c, s, f in zip(centre_mm, size_mm, first.fov_mm, strict=True):
        if abs(c) + s / 2 > f / 2:
            raise ValueError(
                f"spectroscopy: the voxel at {centre_mm} mm leaves the maps of {first.fov_mm} mm"
            )

    def box(where: Any) -> Any:
        """The share of each cell that lies in the voxel, over the cells of a voxel."""
        share = torch.ones_like(where[0])
        for at, c, s, d in zip((where[1], where[0]), centre_mm, size_mm, cell, strict=True):
            share = share * ((s / 2 - (at - c).abs()) / d + 0.5).clamp(0, 1) * (d / s)
        return share[..., None].to(torch.complex64)

    d = acquire(maps, scanner, sequence, box, size_mm[0] * size_mm[1] * thick,
                noise_seed=noise_seed, concentrations=concentrations)  # fmt: skip
    share = box(cell_positions(first))[..., 0].real
    truth = {k: float((v.mean(0) * share).sum()) for k, v in d.held.items()}
    return _spectra(d, sequence, d.signal[:, 0], truth)


def spectroscopic_image(
    maps: Any, scanner: ScannerCondition, sequence: Readout, *, matrix: tuple[int, int],
    noise_seed: int | None, concentrations: Mapping | None = None,
) -> Spectra:  # fmt: skip
    """Phase-encoded spectra of the whole slice, one excitation (times ``averages``) per encode of ``matrix`` ``(ny, nx)``, which takes ``ny nx averages TR``.
    The scalp is excited too: its fat reaches the brain through the side lobes of a voxel."""
    import torch

    first, thick = _grid(maps)
    (h, w), (ny, nx) = first.pd.shape, matrix
    if not (ny > 0 and nx > 0) or h % ny or w % nx:
        raise ValueError(
            f"spectroscopy: matrix {matrix} must divide the cells {(h, w)} of the maps"
        )

    def encode(where: Any) -> Any:
        turn = []
        for at, n, fov in (
            (where[1][:, 0], ny, first.fov_mm[0]),
            (where[0][0], nx, first.fov_mm[1]),
        ):
            k = torch.arange(n, dtype=torch.float64, device=at.device) - n // 2
            turn.append(torch.exp(-2j * math.pi * torch.outer(at / fov, k)))
        both = turn[0][:, None, :, None] * turn[1][None, :, None, :]
        return (both / (h * w)).flatten(2).to(torch.complex64)

    d = acquire(maps, scanner, sequence, encode, first.fov_mm[0] * first.fov_mm[1] * thick,
                noise_seed=noise_seed, concentrations=concentrations)  # fmt: skip
    shift = tuple(_voxel_start(cells, n, first.oversample) for cells, n in ((h, ny), (w, nx)))

    def mean(held: Any) -> Any:
        blocks = held.mean(0).roll(shift, (0, 1)).unflatten(1, (nx, -1)).unflatten(0, (ny, -1))
        return blocks.mean((1, 3))

    return _spectra(
        d, sequence, d.signal.unflatten(1, matrix), {k: mean(v) for k, v in d.held.items()}
    )


def _voxel_start(cells: int, n: int, oversample: int) -> int:
    """How far to roll the cells so that voxel 0 starts at cell 0. Voxel ``n // 2`` is centred on the isocentre, as is voxel
    ``n // 2`` of the matrix the maps were rendered for."""
    size, rendered = cells // n, cells // oversample
    return ((2 * (n // 2) + 1) * size - (2 * (rendered // 2) + 1) * oversample) // 2


def basis(names: tuple[str, ...], sequence: Press, field_t: float, *, width_hz: float = 1.0) -> Any:
    """``(metabolite, sample)`` complex64: the decay of 1 mM of each of ``names`` with lines ``width_hz`` wide and no other relaxation, the
    ``basis`` of the solvers ``quest`` and ``spectrum_basis_fit``. Their amounts are then in mM times what T1 and T2 left."""
    if unknown := sorted(set(names) - set(SPINS)):
        raise ValueError(f"spectroscopy: unknown metabolites {unknown}; known: {sorted(SPINS)}")
    t = np.arange(sequence.samples) / sequence.bandwidth_hz
    f0 = sequence.nucleus.gamma_mhz_t * float(field_t)
    out = np.zeros((len(names), len(t)), complex)
    for row, name in zip(out, names, strict=True):
        for system in SPINS[name]:
            hz, amount = sequence.lines(system, f0)
            row += np.exp(2j * np.pi * np.outer(t, hz)) @ amount
    return (out * np.exp(-np.pi * width_hz * t) / WATER_PROTONS_MM).astype(np.complex64)
