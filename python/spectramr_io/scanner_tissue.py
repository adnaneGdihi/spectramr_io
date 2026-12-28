"""A played sequence by tissue: the states of the engine once per tissue, the cells summed by a
non-uniform transform.

The coherences of a cell depend on its T1, T2, ADC and flip angle alone, so an object of a few tissues
(at most ``MAX_TISSUES``) needs the state graph once for each, on the host. A readout then samples
the Fourier transform of a few weighted images, ``scanner_factor.skeleton`` rows of what the readouts
see of the cells, wherever gradient errors and motion put its samples. The states and what is left out
of them are those of ``play`` for the sequence as written; ``Played.fit_error`` is the error of the
fit alone, at the samples ``scanner_tissue_check`` looks at.
Refused by name: concomitant fields, nonlinear gradients, more tissues. The result is SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from spectramr_io import _native, dispatch, scanner_errors
from spectramr_io._kept import Kept, frozen
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.scanner_tissue_check import refuse
from spectramr_io.scanner_tissue_fit import Cells, Seen
from spectramr_io.scanner_tissue_sum import add
from spectramr_io.sequence_entries import noise_levels
from spectramr_io.tissue_maps import refuse_tensor

__all__ = ["MAX_TISSUES", "play_stack_tissues"]

#: Tissues one play may hold: above it the engine's own sum over the cells is the better one.
MAX_TISSUES = 64
_PLANS = Kept(16)
_MERGE = scanner_errors.ScannerErrors.eddy_merge_per_m


def _tissues(layers: Sequence[Any], b1: Any) -> tuple[Any, Any, Any, Any]:
    """``(index of the occupied cells, tissue of each, (5, T) table on the host, occupied values)``."""
    import torch

    for m in layers:
        refuse_tensor(m, "play")
    flat = {n: torch.stack([getattr(m, n) for m in layers]).flatten() for n in
            ("t1_ms", "t2_ms", "pd", "adc", "ppm")}  # fmt: skip
    if not bool(
        torch.stack([v.isfinite().all() for v in flat.values()]).all() & (flat["pd"] >= 0).all()
    ):
        raise ValueError("play: a cell holds a non-finite value or a negative pd")
    index = torch.nonzero(flat["pd"] > 0).flatten()
    maps = {n: v[index] for n, v in flat.items()}
    adc = maps["adc"] if layers[0].adc_known else torch.zeros_like(maps["adc"])
    rows = torch.stack([maps["t1_ms"], maps["t2_ms"], adc, b1.flatten()[index]])
    kinds, kind = torch.unique(rows, dim=1, return_inverse=True)
    if kinds.shape[1] > MAX_TISSUES:
        raise refuse(f"the object has {kinds.shape[1]} tissues, more than {MAX_TISSUES}")
    mass = torch.bincount(kind, weights=maps["pd"].double(), minlength=kinds.shape[1])
    table = torch.cat([kinds.double(), mass[None]]).cpu().numpy()
    if not (table[:2] > 0).all():
        raise ValueError("play: a cell holds pd > 0 but t1_ms or t2_ms <= 0")
    table[:2] *= 1e-3
    return index, kind, table, maps


def _shared(index: Any, kind: Any, maps: dict, cells: int, states: int) -> tuple:
    """The cells of ``states`` objects on one grid of ``cells`` with every pair of a place and a
    material listed once, and for each object its places in that list."""
    import torch

    _, stuff = torch.unique(
        torch.stack([kind.double(), maps["pd"].double(), maps["ppm"].double()]),
        dim=1, return_inverse=True,
    )  # fmt: skip
    of = index // cells
    pair = (index % cells) * (stuff.amax() + 1 if len(stuff) else 1) + stuff
    listed, back = torch.unique(pair, return_inverse=True)
    one = torch.zeros_like(listed).index_copy_(0, back, torch.arange(len(back), device=back.device))
    maps = {n: v[one] for n, v in maps.items()}
    return index[one] % cells, kind[one], maps, [back[of == s] for s in range(states)]


def _planned(
    seq: Any, layer_mm: float, min_amplitude: float, pairs: Any, turns: str | None, **grid: Any
) -> tuple:
    """``(plan, info)`` of the sequence as written, kept: errors and motion are not in it, except
    for how the object ``turns``, which decides the states that a readout may see."""
    pairs = pairs or None

    def make() -> tuple[Any, dict]:
        plan = _native.sequence_plan(
            seq.native, slice_mm=layer_mm, offset_mm=0.0, concomitant=None,
            min_amplitude=min_amplitude, layers=pairs, turns=turns, **grid,
        )  # fmt: skip
        return plan, plan.info()

    key = (
        float(layer_mm),
        float(min_amplitude),
        frozen(pairs),
        turns,
        *(frozen(v) for v in grid.values()),
    )
    return _PLANS.of(seq.native, key, make)


def play_stack_tissues(
    seq: Any, layers: Sequence[Any], scanner: Any, *, matrix: tuple[int, int], z_mm: Sequence[float],
    layer_mm: float, weight: float, scales: Any, voxel_z: tuple[int, int, float, float],
    noise_std_of: Any, noise_seed: int | None, t2_prime_ms: Any, min_amplitude: float,
    threads: int | None, coils: Any, pairs: Any = None, readouts: list[bool] | None = None,
    densities: Any = None, states: bool = False,
) -> Any:  # fmt: skip
    """``scanner_volume._play_stack`` by tissue: the same arguments and result. ``densities`` ``(P, h, w)``
    within [-1, 1] gives the noise-free signal ``(P * coil, sample)`` of the object with its proton
    density times each of them instead, for the states of one play. With ``states`` the ``layers`` are not
    a stack but states of one layer, played together: ``signal`` then is ``(state, coil, sample)``,
    without noise. Not both."""
    import numpy as np
    import torch

    from spectramr_io.scanner_fields import positions
    from spectramr_io.scanner_twin import Played, _convert, _seed, _spread
    from spectramr_io.scanner_volume import _layered

    errors = scanner.errors or scanner_errors.ScannerErrors()
    bend = errors.gradient_nonlinearity
    if getattr(scanner, "factors", None) is not None:
        raise refuse("flowing blood in a patient that moves is not in it")
    if scanner.concomitant or (bend is not None and not bend.linear()):
        raise refuse("concomitant fields and nonlinear gradients are not in it")
    if any(a for a, _ in errors.eddy) and errors.eddy_merge_per_m != _MERGE:
        raise refuse(
            f"eddy_merge_per_m={errors.eddy_merge_per_m} is a setting of the cells, which merge the "
            f"states of an eddy current; leave it at {_MERGE}"
        )
    if scales is not None:
        raise refuse("a slice profile that is not symmetric, or that of a slab, is not in it")
    first = layers[0]
    if float(scanner.field_t) != float(first.field_t):
        raise ValueError(
            f"play: scanner.field_t {scanner.field_t} is not maps.field_t {first.field_t}"
        )
    layers = [scanner_errors.as_played(m, errors.fat_suppression) for m in layers]
    device = first.pd.device
    if states and (noise_seed is not None or len(z_mm) != 1):
        raise ValueError("play: states are those of one layer, and take no noise")
    shape = (1 if states else len(layers), *first.pd.shape)
    b0, b1 = (_layered(n, getattr(scanner, n), shape, device) for n in ("b0_hz", "b1_scale"))
    index, kind, table, maps = _tissues(layers, b1.expand(len(layers), -1, -1))
    members: Sequence[Any] = ()
    if states:
        index, kind, maps, members = _shared(index, kind, maps, math.prod(shape), len(layers))
    fov, (ny, nx), os = tuple(float(v) for v in first.fov_mm), matrix, shape[2] // matrix[1]
    grid = {"matrix": (ny, nx), "fov_mm": fov, "field_t": float(first.field_t)}
    turns = scanner_errors.turns(errors.motion)
    plan, info = _planned(seq, layer_mm, min_amplitude, pairs, turns, cells=shape[1:], **grid)
    if info["b_max"] > 100.0 and not first.adc_known:
        raise ValueError(
            f"play: b = {info['b_max']:.0f} s/mm^2 needs an ADC map, and maps.adc_known is false"
        )
    samples = info["samples"]
    if len(set(samples)) != 1:
        raise refuse("readouts of different length are not in it")
    moves, of_excitation = scanner_errors.poses(errors.motion, seq)
    if moves and bool(b1.amax() > b1.amin()):
        raise refuse("a B1 map that a moving object passes through is not in it")
    delay = [v * 1e-6 for v in errors.gradient_delay_us]
    eddy = [(a, t * 1e-3) for a, t in errors.eddy if a]
    std = noise_levels(info["dwell_s"], {
        **grid, "slice_mm": layer_mm, "noise_std": noise_std_of, "snr0": scanner.snr0_at_3t,
        "noise_crossover_t": float(scanner.noise_crossover_t),
    })  # fmt: skip
    merged = fit_error = 0.0
    count, k_played = len(samples), info["k"].copy() if any(delay) or eddy else None
    if densities is not None and (
        states or noise_seed is not None or scanner.digitiser is not None
    ):
        raise ValueError("play by tissue: densities are noise-free and not for several states")
    wide = len(coils) * (max(len(members), 1) if densities is None else len(densities))
    out = coils.new_zeros((wide, count, samples[0]))
    if index.numel():
        where = positions(shape[1:], matrix, fov, device=device)[:, None].repeat(1, shape[0], 1, 1)
        where[2] = where.new_tensor(z_mm)[:, None, None]
        prime = None if t2_prime_ms is None else _layered("t2_prime_ms", t2_prime_ms, shape, device)
        if prime is not None and not bool((prime > 0).all()):
            raise ValueError("play: a cell holds a t2_prime_ms that is not positive")
        spread = _spread(scanner, first.pd, shape[0])
        if spread is not None:
            spread = spread[:, None].expand(3, *shape) if spread.ndim == 3 else spread
            spread = spread.flatten(1)[:, index].double()
        cells = Cells(
            where.flatten(1)[:, index], maps["pd"], maps["t2_ms"].double() * 1e-3,
            maps["ppm"].double() * (GAMMA_MHZ_T * float(first.field_t)),
            None if prime is None else prime.flatten()[index].double() * 1e-3, spread, kind, index,
        )  # fmt: skip
        poses = None
        if moves:
            poses = tuple(
                torch.as_tensor(np.stack([m[i] for m in moves]), device=device) for i in (0, 1)
            )
        seen = Seen(coils, b0, poses, (os, matrix, fov, *voxel_z))
        got = _native.sequence_tissues(
            plan, seq.native, table, delay, eddy, seen.reach(cells),
            [[*r.reshape(-1), *(d * 1e-3)] for r, d in moves] or None, of_excitation or None,
        )  # fmt: skip
        merged = float(got["merged"])
        k_played = None if k_played is None else got["q"].reshape(-1, 3)
        pose = np.asarray(of_excitation or [0])[
            info["excitation"] if moves else np.zeros(count, int)
        ]
        step = [v * 1e-3 for v in (layer_mm, fov[0] / shape[1], fov[1] / shape[2])]
        centre = (-z_mm[0] / layer_mm, *((n // 2 + 0.5) * os - 0.5 for n in matrix))
        fit_error = add(
            out,
            got,
            info["t_s"].reshape(count, -1),
            pose,
            seen,
            cells,
            step,
            centre,
            shape,
            readouts,
            members,
            None
            if densities is None
            else densities[:, None].expand(-1, *shape).flatten(1)[:, index],
        )
        out *= weight / (os * os * math.sqrt(ny * nx))
    signal = out.flatten(1)
    if states:
        signal = signal.unflatten(0, (len(members), -1))
    if noise_seed is not None:
        level = np.repeat(std, samples).astype(np.float32)
        signal = dispatch.op(
            "scanner_twin:noise", signal, torch.from_numpy(level).to(device),
            seed=_seed("noise_seed", noise_seed), threads=threads,
        )  # fmt: skip
    played = Played(
        signal=signal, k=info["k"].copy(), t_s=info["t_s"].copy(), samples=list(samples),
        noise_std=std, states=info["states"], dropped=info["dropped"], k_played=k_played,
        merged=merged, fit_error=fit_error,
    )  # fmt: skip
    return _convert(played, scanner)
