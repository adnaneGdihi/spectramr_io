"""Magnetisation transfer and CEST scans of a patient with exchanging pools. SIMULATED.

:func:`acquire_mt` scans without and with an off-resonance saturation train, :func:`acquire_cest` once
per saturation offset. For every image ``saturation:prepare`` (``kernels/saturation``) solves the
Bloch-McConnell equations of a cell, with the scanner's B0 and B1+, up to the excitation. The proton
density is weighed by the result and the sequence is played by ``scanner_twin.play``, with its coils,
noise, off-resonance and gradient errors.

The ``.seq`` file holds the readout alone: the train is not in it and must fit the idle time of the
repetition. Model and assumptions: ``docs/saturation-twin.md``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from spectramr_io import _native, dispatch
from spectramr_io.contrast_signal import FROZEN
from spectramr_io.saturation_entries import PREPARE
from spectramr_io.scanner_twin import ScannerCondition, _convert, _object, object_coils, play
from spectramr_io.sequence_encoding import Encoding, encode, played_kspace
from spectramr_io.sequence_library import write_sequence
from spectramr_io.tissue_maps import Slab
from spectramr_io.tissue_pools import TissuePools

__all__ = ["Readout", "SaturationScan", "SaturationTrain", "acquire_cest", "acquire_mt", "prepared"]

#: MHz/T, as the sequence engine's.
_GAMMA = 42.577
#: Equal steps of a Gaussian pulse, which is cut at three standard deviations.
_STEPS = 32


@dataclass(frozen=True)
class SaturationTrain:
    """``pulses`` pulses of ``pulse_ms``, ``gap_ms`` apart, then a spoiler and ``delay_ms`` to the
    excitation. ``b1_ut`` is the root mean square over one pulse, in microtesla. ``shape`` is ``block``
    or ``gaussian``. The pulses keep one phase; nothing is spoiled between them."""

    b1_ut: float
    pulse_ms: float
    pulses: int = 1
    gap_ms: float = 0.0
    shape: str = "block"
    delay_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.shape not in ("block", "gaussian"):
            raise ValueError(f"unknown shape {self.shape!r}; known: ['block', 'gaussian']")
        if isinstance(self.pulses, bool) or not isinstance(self.pulses, int) or self.pulses < 1:
            raise ValueError(f"pulses must be a positive int, got {self.pulses!r}")
        for name in ("b1_ut", "pulse_ms"):
            if not (math.isfinite(v := getattr(self, name)) and v > 0):
                raise ValueError(f"{name} must be positive, got {v!r}")
        for name in ("gap_ms", "delay_ms"):
            if not (math.isfinite(v := getattr(self, name)) and v >= 0):
                raise ValueError(f"{name} must not be negative, got {v!r}")
        if self.pulses == 1 and self.gap_ms:
            raise ValueError("gap_ms needs more than one pulse")

    @property
    def duration_ms(self) -> float:
        return self.pulses * self.pulse_ms + (self.pulses - 1) * self.gap_ms

    def steps(self) -> list[float]:
        """Relative amplitudes of equal steps of one pulse, root mean square 1."""
        if self.shape == "block":
            return [1.0]
        at = [((i + 0.5) / _STEPS - 0.5) * 6.0 for i in range(_STEPS)]
        raw = [math.exp(-0.5 * x * x) for x in at]
        rms = math.sqrt(sum(v * v for v in raw) / _STEPS)
        return [v / rms for v in raw]


@dataclass(frozen=True)
class Readout:
    """How an image is read. ``gradient_echo``: a train before every line, the magnetisation in its
    steady state (give ``dummies``, as for any play). ``echo_planar``: one train and one excitation per
    image, images ``tr_ms`` apart, the first from equilibrium, each starting with what the one before
    left. ``lines`` are the phase encodes that are read (None: all); ``sequence`` holds further options
    of the family of ``sequence_library``."""

    family: str
    matrix: tuple[int, int]
    tr_ms: float
    te_ms: float
    flip_deg: float
    lines: Sequence[int] | None = None
    sequence: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.family not in ("gradient_echo", "echo_planar"):
            raise ValueError(
                f"unknown family {self.family!r}; known: ['echo_planar', 'gradient_echo']"
            )
        if self.family == "echo_planar" and "dummies" in self.sequence:
            raise ValueError("echo_planar excites once per image: it takes no dummies")
        if "partitions" in self.sequence:
            raise ValueError("saturation: a 3-D readout is not served")
        if self.lines is not None:
            lines = [int(v) for v in self.lines]
            ny = self.matrix[0]
            if not lines or len(set(lines)) != len(lines) or not set(lines) <= set(range(ny)):
                raise ValueError(f"lines must be distinct phase encodes of 0 to {ny - 1}")

    def encoding(self, maps: Any) -> Encoding:
        # The time between echo-planar images is that of the cycle, not of the file.
        tr = {"tr_ms": self.tr_ms} if self.family == "gradient_echo" else {}
        return encode(write_sequence(
            self.family, matrix=self.matrix, fov_mm=maps.fov_mm, slice_mm=float(maps.slice_mm),
            te_ms=self.te_ms, flip_deg=self.flip_deg, **tr, **self.sequence,
        ))  # fmt: skip


@dataclass(frozen=True)
class SaturationScan:
    """``kspace`` ``(image, coil, ny, nx)`` complex64 centred, 0 on lines not read; ``sampled`` bool
    ``(ny, nx)``. ``offsets_ppm`` float32 ``(image,)`` from the nominal water line, positive downfield
    (amide at +3.5); ``b1_ut`` the amplitude of each image, 0 without saturation. ``weight``
    ``(image, ny, nx)`` is the noise-free truth: the water magnetisation before the excitation, over
    the steady state of a single pool without saturation (gradient echo) or over equilibrium (echo
    planar), mean over the protons of a voxel."""

    kspace: Any
    sampled: Any
    offsets_ppm: Any
    b1_ut: tuple[float, ...]
    weight: Any
    bound_fraction: Any
    coil_maps: Any
    record: dict
    simulated: bool = True


def _refuse(maps: Any, pools: Any, scanner: ScannerCondition) -> None:
    if isinstance(maps, Slab):
        raise ValueError("saturation: a Slab is not served; scan its layers")
    if not isinstance(pools, TissuePools):
        raise TypeError(f"pools must be TissuePools, got {type(pools).__name__}")
    if getattr(maps, "flow", None) is not None:
        raise ValueError("saturation: flowing blood is not served; leave out maps.flow")
    if FROZEN in getattr(maps, "record", {}):
        raise ValueError("saturation: maps of a frozen contrast hold no T1 to saturate")
    if float(pools.field_t) != float(maps.field_t):
        raise ValueError(f"the pools are of {pools.field_t} T, the maps of {maps.field_t} T")
    rows = (3 + 2 * len(pools.solutes), *maps.pd.shape)
    if tuple(pools.values.shape) != rows or pools.values.dtype != maps.pd.dtype:
        raise ValueError(f"pools.values must be float32 {rows}, got {tuple(pools.values.shape)}")
    if scanner.errors is not None:
        served = {"gradient_delay_us", "eddy", "gradient_nonlinearity"}
        if names := sorted(set(scanner.errors.beyond_scan()) - served):
            raise ValueError(f"saturation: {', '.join(names)} of the scanner is not served")


def prepared(
    maps: Any, pools: TissuePools, scanner: ScannerCondition, train: SaturationTrain,
    images: Sequence[tuple[float, float]], *, tr_ms: float, flip_deg: float, steady: bool,
    threads: int | None = None,
) -> Any:  # fmt: skip
    """The weight ``(image, h, w)`` on the object grid of ``images`` ``(offset ppm, b1 uT)``: water
    magnetisation before the excitation. ``steady``: each image in its steady state of ``tr_ms``, over
    that of a single pool without saturation; else one after the other from equilibrium, over it."""
    _refuse(maps, pools, scanner)
    t1, t2, pd, _, ppm, b0, b1 = _object(maps, scanner)
    steps = train.steps()
    spec = _native.SaturationSpec(
        field_t=float(maps.field_t),
        solutes=[[s.ppm, s.t1_ms * 1e-3, s.t2_ms * 1e-3] for s in pools.solutes.values()],
        bound_t1_s=pools.bound_t1_ms * 1e-3, lineshape=pools.lineshape, pulse=steps,
        step_s=train.pulse_ms * 1e-3 / len(steps), pulses=train.pulses, gap_s=train.gap_ms * 1e-3,
        delay_s=train.delay_ms * 1e-3, tr_s=float(tr_ms) * 1e-3, flip_deg=float(flip_deg),
        steady=bool(steady), images=[[float(o), float(a)] for o, a in images],
    )  # fmt: skip
    return dispatch.op(PREPARE, t1, t2, pd, ppm, b0, b1, pools.values, spec=spec, threads=threads)


def _played(run: Any, maps: Any, weight: Any, scanner: ScannerCondition, seed: int | None) -> Any:
    """The scan of ``maps`` with their magnetisation times ``weight``. A train near the water line can
    leave it inverted: those cells are played alone and subtracted, a density being positive."""
    if not bool((weight < 0).any()):
        return run(replace(maps, pd=maps.pd * weight), scanner, seed)
    exact = replace(scanner, digitiser=None)
    up, down = (
        run(replace(maps, pd=maps.pd * w.clamp(min=0.0)), exact, s)
        for w, s in ((weight, seed), (-weight, None))
    )
    return _convert(replace(up, signal=up.signal - down.signal), scanner)


def _acquire(
    maps: Any, pools: TissuePools, scanner: ScannerCondition, train: SaturationTrain,
    readout: Readout, images: list[tuple[float, float]], noise_seed: int | None, kind: str,
    threads: int | None, options: dict,
) -> SaturationScan:  # fmt: skip
    import numpy as np
    import torch
    from torch.nn import functional as F

    _refuse(maps, pools, scanner)
    ny, nx = (int(n) for n in readout.matrix)
    if tuple(maps.pd.shape) != (ny * maps.oversample, nx * maps.oversample):
        raise ValueError(f"matrix {(ny, nx)} does not fit maps of {tuple(maps.pd.shape)} cells")
    code = readout.encoding(maps)
    events = code.sequence.timeline()
    read_ms = max(float(e.sample_times_s[-1] - e.t_excitation_s) for e in events) * 1e3
    idle = readout.tr_ms - read_ms
    if train.duration_ms + train.delay_ms > idle:
        raise ValueError(
            f"saturation: the train of {train.duration_ms:g} ms and its delay of {train.delay_ms:g} ms "
            f"do not fit in the {idle:.1f} ms that a TR of {readout.tr_ms:g} ms leaves after the readout"
        )
    weight = prepared(
        maps, pools, scanner, train, images, tr_ms=readout.tr_ms, flip_deg=readout.flip_deg,
        steady=readout.family == "gradient_echo", threads=threads,
    )  # fmt: skip
    of_readout = [int(np.rint(e.k[0, 1] * maps.fov_mm[0] * 1e-3)) + ny // 2 for e in events]
    wanted = None if readout.lines is None else {int(v) for v in readout.lines}
    readouts = None if wanted is None else [row in wanted for row in of_readout]
    coils = object_coils(scanner, maps, (ny, nx), threads)
    fixed = replace(scanner, coil_maps=coils, coil_seed=None)
    kspace, sampled = [], None
    run = lambda m, s, seed: play(  # noqa: E731
        code.sequence, m, s, matrix=(ny, nx), noise_seed=seed, readouts=readouts, threads=threads,
        **options,
    )  # fmt: skip
    for e, w in enumerate(weight):
        seed = None if noise_seed is None else (noise_seed + e) % 2**64
        out = _played(run, maps, w, fixed, seed)
        grid, sampled = played_kspace(out.signal, code, (ny, nx), maps.fov_mm)
        kspace.append(grid)
    series = torch.stack(kspace)
    if wanted is not None:
        row = torch.zeros(ny, dtype=torch.bool, device=series.device)
        row[sorted(wanted)] = True
        sampled = sampled & row[:, None]
        series = series * sampled
    pool = lambda t: F.avg_pool2d(t[:, None], maps.oversample)[:, 0]  # noqa: E731
    protons = pool(maps.pd[None])
    over = lambda t: pool(t * maps.pd) / torch.where(protons > 0, protons, 1.0)  # noqa: E731
    record = {
        "simulated": "SIMULATED", "kind": kind, "train": asdict(train),
        "readout": {**asdict(readout), "lines": None if wanted is None else sorted(wanted)},
        "images": [list(v) for v in images], "noise_seed": noise_seed, "pools": pools.record,
        "field_t": float(maps.field_t), "lineshape": pools.lineshape,
    }  # fmt: skip
    return SaturationScan(
        kspace=series, sampled=sampled, weight=over(weight), coil_maps=coils, record=record,
        offsets_ppm=torch.tensor([o for o, _ in images], dtype=torch.float32, device=series.device),
        b1_ut=tuple(a for _, a in images), bound_fraction=over(pools.bound_fraction[None])[0],
    )  # fmt: skip


def acquire_mt(
    maps: Any, pools: TissuePools, scanner: ScannerCondition, *, train: SaturationTrain,
    offset_hz: float, readout: Readout, noise_seed: int | None, threads: int | None = None,
    **options: Any,
) -> SaturationScan:  # fmt: skip
    """Two images, without and with ``train`` at ``offset_hz`` from the nominal water line: the pair the
    magnetisation transfer ratio is formed of. ``options`` are those of ``play`` (``t2_prime_ms``,
    ``min_amplitude``, ``method``)."""
    if not math.isfinite(offset_hz) or offset_hz == 0:
        raise ValueError(f"acquire_mt: offset_hz must be off the water line, got {offset_hz!r}")
    ppm = float(offset_hz) / (_GAMMA * float(maps.field_t))
    images = [(ppm, 0.0), (ppm, float(train.b1_ut))]
    return _acquire(
        maps, pools, scanner, train, readout, images, noise_seed, "magnetisation_transfer",
        threads, options,
    )  # fmt: skip


def acquire_cest(
    maps: Any, pools: TissuePools, scanner: ScannerCondition, *, train: SaturationTrain,
    offsets_ppm: Sequence[float], readout: Readout, noise_seed: int | None,
    threads: int | None = None, **options: Any,
) -> SaturationScan:  # fmt: skip
    """One image per entry of ``offsets_ppm``, in that order, ``train`` at that offset from the nominal
    water line. Include one far from water (100 ppm or more) as the reference of the Z-spectrum.
    ``options`` as :func:`acquire_mt`."""
    offsets = [float(o) for o in offsets_ppm]
    if not offsets or not all(math.isfinite(o) for o in offsets):
        raise ValueError("acquire_cest: offsets_ppm needs finite offsets")
    images = [(o, float(train.b1_ut)) for o in offsets]
    return _acquire(
        maps, pools, scanner, train, readout, images, noise_seed, "cest", threads, options
    )
