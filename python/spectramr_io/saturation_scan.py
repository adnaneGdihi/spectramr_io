"""Magnetisation transfer and CEST scans of a patient with exchanging pools. SIMULATED.

:func:`acquire_mt` scans without and with an off-resonance saturation train, :func:`acquire_cest` once
per saturation offset. For every image ``saturation:prepare`` (``kernels/saturation``) solves the
Bloch-McConnell equations of a cell, with the scanner's B0 and B1+, up to the excitation. The proton
density is weighed by the result and the sequence is played by ``scanner_twin.play``, with its coils,
noise, off-resonance and gradient errors.

The ``.seq`` file holds the readout alone: the train is not in it and must fit the idle time of the
repetition. The head may lie elsewhere in every image (``poses``). Model and assumptions: ``docs/saturation-twin.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

from spectramr_io import _native, dispatch, scanner_errors
from spectramr_io.pool_values import asymmetry_check
from spectramr_io.saturation_check import (
    check_patient,
    check_poses,
    check_saturation,
    native_spec,
)
from spectramr_io.saturation_entries import PREPARE
from spectramr_io.saturation_protocol import Readout, SaturationTrain
from spectramr_io.scanner_fields import positions
from spectramr_io.scanner_twin import ScannerCondition, _convert, _object, object_coils, play
from spectramr_io.sequence_encoding import played_kspace
from spectramr_io.tissue_pools import TissuePools

__all__ = [
    "Readout",
    "SaturationScan",
    "SaturationTrain",
    "acquire_cest",
    "acquire_mt",
    "check_saturation",
    "prepared",
]


@dataclass(frozen=True)
class SaturationScan:
    """``kspace`` ``(image, coil, ny, nx)`` complex64 centred, 0 on lines not read; ``sampled`` bool
    ``(ny, nx)``. ``offsets_ppm`` float32 ``(image,)`` from the nominal water line, positive downfield
    (amide at +3.5); ``b1_ut`` the amplitude of each image, 0 without saturation. ``weight``
    ``(image, ny, nx)`` is the noise-free truth: the water magnetisation before the excitation, over
    the steady state of a single pool without saturation (gradient echo) or over equilibrium (echo
    planar), mean over the protons of a voxel. ``noise_std`` float64 ``(image, ny)`` is the noise
    level of each line as ``Played.noise_std``, per real and imaginary part: what ``noise_seed`` draws
    from, given without a seed too, 0 on lines not read. ``motion`` float64 ``(image, 3)`` is the pose
    of the head in each image: tx, ty (mm) and rz (degrees). ``weight`` and ``bound_fraction`` are those
    of the head at rest, the pose of ``maps``."""

    kspace: Any
    sampled: Any
    offsets_ppm: Any
    b1_ut: tuple[float, ...]
    weight: Any
    bound_fraction: Any
    coil_maps: Any
    record: dict
    noise_std: Any
    simulated: bool = True
    motion: Any = None


def prepared(
    maps: Any, pools: TissuePools, scanner: ScannerCondition, train: SaturationTrain,
    images: Sequence[tuple[float, float]], *, tr_ms: float, flip_deg: float, steady: bool,
    poses: Any = None, threads: int | None = None,
) -> Any:  # fmt: skip
    """The weight ``(image, h, w)`` on the object grid of ``images`` ``(offset ppm, b1 uT)``: water
    magnetisation before the excitation. ``steady``: each image in its steady state of ``tr_ms``, over
    that of a single pool without saturation; else one after the other from equilibrium, over it.
    ``poses`` is the ``(tx mm, ty mm, rz deg)`` of each image: B0 and B1+ stay with the scanner, so a cell
    is saturated and excited by those of the place it lies at in each image, and the state it leaves goes
    on into the next."""
    import numpy as np
    import torch

    poses = check_poses(poses, len(images))
    check_patient(maps, pools, scanner)
    t1, t2, pd, _, ppm, b0, b1 = _object(maps, scanner)
    varies = any(isinstance(v, torch.Tensor) for v in (scanner.b0_hz, scanner.b1_scale))
    fields = None
    if varies and poses.any():
        matrix = tuple(n // maps.oversample for n in pd.shape)
        where = positions(tuple(pd.shape), matrix, maps.fov_mm, device=pd.device)
        grid = (maps.oversample, matrix, maps.fov_mm, 1, 1, float(maps.slice_mm), 0.0)
        distinct, fields = np.unique(poses, axis=0, return_inverse=True)
        fields = [int(i) for i in fields.reshape(-1)]
        moves = [
            (scanner_errors.rotation((0.0, 0.0, rz)), np.array([tx, ty, 0.0]))
            for tx, ty, rz in distinct
        ]
        still = torch.stack((b0, b1))
        seen = scanner_errors.moved_fields(still[:, None], where, moves, grid)
        # At rest the fields are those given, without the rounding of interpolation.
        for i in np.flatnonzero(~distinct.any(1)):
            seen[i] = still
        b0, b1 = seen.unbind(1)
    spec = native_spec(
        maps.field_t, pools.solutes, pools.lineshape, pools.bound_t1_ms, train, images, tr_ms,
        flip_deg, steady, fields,
    )  # fmt: skip
    return dispatch.op(
        PREPARE, t1, t2, pd, ppm, b0, b1, pools.by_line(), spec=spec, threads=threads
    )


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
    readout: Readout, noise_seed: int | None, poses: Any, kind: str, threads: int | None,
    options: dict, **offsets: Any,
) -> SaturationScan:  # fmt: skip
    import numpy as np
    import torch
    from torch.nn import functional as F

    code, images = check_saturation(
        maps=maps, pools=pools, scanner=scanner, train=train, readout=readout, noise_seed=noise_seed,
        poses=poses, **offsets, **options,
    )  # fmt: skip
    poses = check_poses(poses, len(images))
    events = code.sequence.timeline()
    ny, nx = (int(n) for n in readout.matrix)
    weight = prepared(
        maps, pools, scanner, train, images, tr_ms=readout.tr_ms, flip_deg=readout.flip_deg,
        steady=readout.steady, poses=poses, threads=threads,
    )  # fmt: skip
    of_readout = [int(np.rint(e.k[0, 1] * maps.fov_mm[0] * 1e-3)) + ny // 2 for e in events]
    wanted = None if readout.lines is None else {int(v) for v in readout.lines}
    readouts = None if wanted is None else [row in wanted for row in of_readout]
    coils = object_coils(scanner, maps, (ny, nx), threads)
    fixed = replace(scanner, coil_maps=coils, coil_seed=None)
    kspace, sampled, levels = [], None, np.zeros((len(images), ny))
    run = lambda m, s, seed: play(  # noqa: E731
        code.sequence, m, s, matrix=(ny, nx), noise_seed=seed, readouts=readouts, threads=threads,
        **options,
    )  # fmt: skip
    for e, w in enumerate(weight):
        # Derived, so that scans of consecutive seeds share no image's noise.
        seed = (
            None if noise_seed is None else _native.derive_seed(noise_seed, "saturation_scan", [e])
        )
        there = scanner_errors.held_at(fixed, code.sequence, poses[e].tolist())
        out = _played(run, maps, w, there, seed)
        grid, sampled = played_kspace(out.signal, code, (ny, nx), maps.fov_mm)
        kspace.append(grid)
        levels[e, of_readout] = out.noise_std
    series = torch.stack(kspace)
    if wanted is not None:
        row = torch.zeros(ny, dtype=torch.bool, device=series.device)
        row[sorted(wanted)] = True
        sampled = sampled & row[:, None]
        levels[:, ~row.cpu().numpy()] = 0.0
        series = series * sampled
    pool = lambda t: F.avg_pool2d(t[:, None], maps.oversample)[:, 0]  # noqa: E731
    protons = pool(maps.pd[None])
    over = lambda t: pool(t * maps.pd) / torch.where(protons > 0, protons, 1.0)  # noqa: E731
    record = {
        "simulated": "SIMULATED", "kind": kind, "train": asdict(train),
        "readout": {**asdict(readout), "lines": None if wanted is None else sorted(wanted)},
        "images": [list(v) for v in images], "noise_seed": noise_seed, "pools": pools.record,
        "field_t": float(maps.field_t), "lineshape": pools.lineshape, "poses": poses.tolist(),
    }  # fmt: skip
    if kind == "cest":
        # Pools made by hand name no table.
        table = pools.record.get("table", "standard")
        record["asymmetry_check"] = asymmetry_check(table, float(maps.field_t), train.b1_ut)
    return SaturationScan(
        kspace=series, sampled=sampled, weight=over(weight), coil_maps=coils, record=record,
        offsets_ppm=torch.tensor([o for o, _ in images], dtype=torch.float32, device=series.device),
        b1_ut=tuple(a for _, a in images), bound_fraction=over(pools.bound_fraction[None])[0],
        noise_std=levels, motion=poses,
    )  # fmt: skip


def acquire_mt(
    maps: Any, pools: TissuePools, scanner: ScannerCondition, *, train: SaturationTrain,
    offset_hz: float, readout: Readout, noise_seed: int | None, poses: Any = None,
    threads: int | None = None, **options: Any,
) -> SaturationScan:  # fmt: skip
    """Two images, without and with ``train`` at ``offset_hz`` from the nominal water line: the pair the
    magnetisation transfer ratio is formed of. ``poses`` ``(2, 3)`` moves the head between them: tx, ty
    (mm) and rz (degrees) of each image, as ``functional_nuisance.draw_poses`` gives them. ``options`` are those of ``play`` (``t2_prime_ms``,
    ``min_amplitude``, ``method``)."""
    return _acquire(
        maps, pools, scanner, train, readout, noise_seed, poses, "magnetisation_transfer", threads,
        options, offset_hz=offset_hz,
    )  # fmt: skip


def acquire_cest(
    maps: Any, pools: TissuePools, scanner: ScannerCondition, *, train: SaturationTrain,
    offsets_ppm: Sequence[float], readout: Readout, noise_seed: int | None,
    poses: Any = None, threads: int | None = None, **options: Any,
) -> SaturationScan:  # fmt: skip
    """One image per entry of ``offsets_ppm``, in that order, ``train`` at that offset from the nominal
    water line. Include one far from water (100 ppm or more) as the reference of the Z-spectrum.
    ``poses`` ``(image, 3)`` and ``options`` as :func:`acquire_mt`."""
    return _acquire(
        maps, pools, scanner, train, readout, noise_seed, poses, "cest", threads, options,
        offsets_ppm=offsets_ppm,
    )  # fmt: skip
