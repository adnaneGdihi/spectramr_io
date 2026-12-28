"""``play`` and ``play_volume`` with ``physics=SpinPhysics(...)``. SIMULATED.

The graph of states is that of the sequence engine; ``spin_engine`` carries them, on the device of the maps, through
spins with pools (``spin_exchange``), that move (``spin_travel``), under hard or full pulses (``spin_pulses``).

Limits: a cell is uniform but for the fields that ``b0_spread_hz`` and T2' stand for. Concomitant fields,
gradient nonlinearity and ``method="tissues"`` are refused, and so are full pulses on moving spins.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io import _native, dispatch, scanner_errors, scanner_fields
from spectramr_io.spin_engine import Sheet, run
from spectramr_io.spin_path import moving_parts
from spectramr_io.spin_physics import CellPools, SpinPhysics
from spectramr_io.spin_scene import Layer, Profile, Scene, resting_parts

__all__ = ["refuse", "spin_slice", "spin_stack"]

#: Shares of the nominal flip angles whose coherences are followed where a spin sees less than the whole pulse.
_SHARES = (0.25, 0.5, 0.75, 1.0)


def refuse(
    physics: Any, scanner: Any, method: str, pulses: Any, maps: Sequence[Any]
) -> SpinPhysics:
    """``physics`` checked; raises by name what is not served beside it."""
    from spectramr_io.fat_pulse import FatPulse

    if not isinstance(physics, SpinPhysics):
        raise TypeError(f"play: physics must be a SpinPhysics, got {type(physics).__name__}")
    errors = scanner.errors or scanner_errors.ScannerErrors()
    moves = physics.path is not None or physics.flow is not None
    bend = errors.gradient_nonlinearity
    motion = errors.motion is not None and scanner_errors._moving(errors.motion)
    distorted = any(errors.gradient_delay_us) or any(a for a, _ in errors.eddy)
    flowing = any(getattr(m, "flow", None) is not None for m in maps)
    pools = physics.pools if isinstance(physics.pools, tuple) else (physics.pools,)
    linked = any(p is not None and p.rate is not None and bool(p.rate.any()) for p in pools)
    cases = (
        (method != "cells", f"method {method!r}; use 'cells'"),
        (scanner.concomitant, "concomitant fields"),
        (bend is not None and not bend.linear(), "gradient nonlinearity"),
        (motion, "ScannerErrors(motion=...); give the way as SpinPhysics(path=MotionPath(...))"),
        (isinstance(errors.fat_suppression, FatPulse), "a FatPulse; put the pulse in the sequence"),
        (moves and distorted, "a gradient delay or eddy currents on moving spins"),
        (moves and pulses is not None, "full pulses on moving spins; use ScannerErrors(slice_profile=...)"),
        (linked and distorted, "a gradient delay or eddy currents beside exchange"),
        (pulses is not None and pulses.transmit is not None, "a TransmitArray"),
        (pulses is not None and (distorted or errors.slice_profile != "uniform"),
         "full pulses with a slice_profile, a gradient delay or eddy currents"),
        (physics.path is not None and physics.flow is not None, "blood in an object that moves"),
        (moves and scanner.b0_spread_hz is not None, "b0_spread_hz on moving spins"),
        (flowing and physics.flow is None, "maps.flow without SpinPhysics(flow=FlowHistory())"),
        (physics.flow is not None and not flowing, "a FlowHistory of maps that hold no flow"),
        (getattr(scanner, "factors", None) is not None, "the factors of a scanner_flow"),
    )  # fmt: skip
    for wrong, what in cases:
        if wrong:
            raise ValueError(f"play: SpinPhysics does not serve {what}")
    return physics


def _starts(seq: Any, periods: list[dict]) -> list[float]:
    """The time of the centre of every pulse, s."""
    lengths = np.array([p["dt_s"] for p in periods])
    since = np.concatenate([[0.0], np.cumsum(lengths[:-1])])
    roles = _native.sequence_pulse_roles(seq.native)
    first = next((i for i, (excites, _) in enumerate(roles) if excites), None)
    events = seq.timeline()
    if first is None or not events:
        return since.tolist()
    # The first readout belongs to some excitation: count back from it.
    order = [i for i, (excites, _) in enumerate(roles) if excites]
    at = order[events[0].repetition]
    return (since + events[0].t_excitation_s - since[at]).tolist()


def _pools(physics: SpinPhysics, layers: Sequence[Any]) -> list[CellPools | None]:
    given = physics.pools
    if given is None:
        return [None] * len(layers)
    each = [given] if isinstance(given, CellPools) else list(given)
    if len(each) != len(layers):
        raise ValueError(f"play: {len(each)} CellPools for {len(layers)} layers")
    return list(each)


def spin_stack(
    seq: Any, layers: Sequence[Any], scanner: Any, physics: SpinPhysics, *, matrix: tuple[int, int],
    z_mm: Sequence[float], bins_mm: Any, layer_mm: float, weight: float, voxel_z: tuple, centre_mm: float,
    noise_std_of: Any, noise_seed: int | None, t2_prime_ms: Any, min_amplitude: float, threads: int | None,
    coils: Any, readouts: list[bool] | None, pulses: Any, volume: bool,
) -> Any:  # fmt: skip
    """``scanner_volume._play_stack`` for spins with ``physics``: ``layers`` at ``z_mm``, each of the ``bins_mm`` from
    ``centre_mm`` that make up a slice, ``layer_mm`` thick and of ``weight``."""
    import torch

    from spectramr_io.scanner_twin import Played, _convert, _object, _seed, _spread
    from spectramr_io.scanner_volume import _layered
    from spectramr_io.sequence_entries import _plan
    from spectramr_io.sequence_read import read_periods

    errors = scanner.errors or scanner_errors.ScannerErrors()
    layers = [scanner_errors.as_played(m, errors.fat_suppression) for m in layers]
    first, pd = layers[0], layers[0].pd
    field_t, shape = float(first.field_t), (len(layers), *pd.shape)
    fov = float(first.fov_mm[0]), float(first.fov_mm[1])
    b0, b1 = (_layered(n, getattr(scanner, n), shape, pd.device) for n in ("b0_hz", "b1_scale"))
    if t2_prime_ms is not None:
        t2_prime_ms = _layered("t2_prime_ms", t2_prime_ms, shape, pd.device)
    spread = _spread(scanner, pd, len(layers))
    pools = _pools(physics, layers)
    known = all(
        m.adc_known or (p is not None and p.diffusion is not None)
        for m, p in zip(layers, pools, strict=True)
    )
    kept: dict[str, Any] = {}
    if pulses is not None:
        most = [
            min(180.0, 360.0 * float(np.dot(np.hypot(p["re"], p["im"]), p["dt_s"])))
            for p in _native.sequence_pulses(seq.native, field_t)
        ]
        kept = {"spin_of": [0] * len(most), "spin_flips": [[s * v for v in most] for s in _SHARES]}
    elif errors.slice_profile != "uniform" or physics.path is not None or physics.flow is not None:
        kept = {
            "layers": [([s] * len(_native.sequence_pulse_roles(seq.native)), 0.0) for s in _SHARES]
        }
    plan, info, std = _plan(pd.shape, {
        "native_seq": seq.native, "matrix": matrix, "fov_mm": fov, "slice_mm": float(layer_mm), "field_t": field_t,
        "offset_mm": float(centre_mm), "concomitant": None, "min_amplitude": float(min_amplitude),
        "adc_known": known, "snr0": scanner.snr0_at_3t, "noise_crossover_t": float(scanner.noise_crossover_t),
        "noise_std": noise_std_of, "gradient_delay_s": [v * 1e-6 for v in errors.gradient_delay_us],
        "eddy": [(a, t * 1e-3) for a, t in errors.eddy],
        "merge_per_m": errors.eddy_merge_per_m if any(a for a, _ in errors.eddy) else None, **kept,
    })  # fmt: skip
    periods, seen = _native.sequence_states(plan)
    profile = None
    if pulses is None and (
        errors.slice_profile != "uniform" or physics.path is not None or physics.flow is not None
    ):
        extent = float(first.slice_mm) * errors.slice_extent
        thick = float(first.slice_mm) * (len(layers) if volume else 1)
        profile = Profile(
            seq,
            errors.slice_profile,
            thick,
            thick * errors.slice_extent if volume else extent,
            pd.device,
        )
    scene = Scene(
        seq, field_t, periods, seen, _starts(seq, periods), ([], []) if pulses is not None else read_periods(seq, field_t)[1:], profile, pulses is not None,
        physics, np.asarray(bins_mm, dtype=np.float64), float(layer_mm), float(weight), float(centre_mm),
    )  # fmt: skip
    ny, nx = matrix
    scale = 1.0 / ((pd.shape[1] // nx) ** 2 * np.sqrt(ny * nx))
    sheet = Sheet(
        tuple(pd.shape), (fov[0] * 1e-3, fov[1] * 1e-3), float(layer_mm) * 1e-3, float(scale)
    )
    out = torch.zeros((coils.shape[0], len(info["t_s"])), dtype=torch.complex64, device=pd.device)
    grid = (pd.shape[1] // nx, matrix, fov, *voxel_z)
    for i, (maps, own, z) in enumerate(zip(layers, pools, z_mm, strict=True)):
        _object(
            maps,
            replace(scanner, b0_hz=b0[i], b1_scale=b1[i], errors=None),
            tensor=own is None or own.diffusion is not None,
        )
        where = scanner_fields.positions(
            tuple(pd.shape), matrix, fov, offset_mm=float(z), device=pd.device
        )
        layer = Layer(
            maps, own, float(z), b0[i], b1[i], coils[:, i], None if t2_prime_ms is None else t2_prime_ms[i],
            spread if spread is None or spread.ndim == 3 else spread[:, i], where, grid, (b0, b1, coils),
        )  # fmt: skip
        at = torch.nonzero(maps.pd.flatten() > 0).flatten()
        for part in _parts(scene, layer, at, volume):
            run(seq, (periods, seen), scene.starts, part, sheet, out, readouts)
    if pulses is not None:
        from spectramr_io.full_pulses import demodulated

        out = demodulated(seq, out, info["t_s"], info["samples"], field_t)
    if noise_seed is not None:
        per = torch.from_numpy(np.repeat(std, info["samples"]).astype(np.float32)).to(pd.device)
        out = dispatch.op(
            "scanner_twin:noise",
            out.contiguous(),
            per,
            seed=_seed("noise_seed", noise_seed),
            threads=threads,
        )
    keys = ("k", "t_s", "samples", "states", "dropped")
    got: dict[str, Any] = {
        key: np.copy(info[key]) if isinstance(info[key], np.ndarray) else info[key] for key in keys
    }
    if "k_nominal" in info:
        got["k"], got["k_played"] = info["k_nominal"].copy(), info["k"].copy()
    return _convert(Played(signal=out, noise_std=std, **got), scanner)


def _parts(scene: Scene, layer: Layer, at: Any, volume: bool) -> Any:
    """The parts of a layer, by what of it moves."""
    if not len(at):
        return ()
    physics = scene.physics
    if physics.path is not None:
        return moving_parts(scene, layer, at, volume)
    if physics.flow is not None:
        from spectramr_io.spin_blood import blood_parts

        return blood_parts(scene, layer, at)
    return resting_parts(scene, layer, at)


def spin_slice(
    seq: Any, maps: Any, scanner: Any, physics: SpinPhysics, *, matrix: tuple[int, int], offset_mm: float,
    pulses: Any, threads: int | None, **kw: Any,
) -> Any:  # fmt: skip
    """``play`` of one slice with ``physics``."""
    from spectramr_io.full_pulses import selective
    from spectramr_io.scanner_volume import _coils, _noise_std

    errors = scanner.errors or scanner_errors.ScannerErrors()
    thick, bins, extent = float(maps.slice_mm), 1, 1.0
    if pulses is not None and selective(seq):
        bins, extent = pulses.slice_bins, pulses.slice_extent
    elif errors.slice_profile != "uniform":
        bins, extent = errors.slice_bins, errors.slice_extent
    elif physics.flow is not None:
        bins = physics.flow.bins
    elif physics.path is not None and physics.path.through():
        bins = errors.slice_bins
    dz = thick * extent / bins
    return spin_stack(
        seq, [maps], scanner, physics, matrix=matrix, z_mm=[offset_mm],
        bins_mm=(np.arange(bins) + 0.5) * dz - 0.5 * bins * dz, layer_mm=dz, weight=dz / thick,
        voxel_z=(1, 1, 1.0, offset_mm), centre_mm=offset_mm,
        noise_std_of=None if bins == 1 else _noise_std(seq, maps, scanner, matrix, thick),
        coils=_coils(scanner, maps, (1, *maps.pd.shape), matrix, threads), threads=threads, pulses=pulses,
        volume=False, **kw,
    )  # fmt: skip
