"""A sequence played through a stack of layers along z, with the errors of ``scanner_errors``.

``play_volume`` is the 3-D acquisition: every layer carries its own maps, fields and coils, and the
sequence's z gradients encode them. A 2-D play with a slice profile is the same sum over bins of
one slice. The layers do not interact, so each is one run of the sequence engine at its z position,
with the sinc of its own thickness along kz. Within a layer the maps are uniform in z.

Fields moved by motion are interpolated (bi- or trilinear, edge values held outside the grid).
The result is SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import Any

from spectramr_io import _native, dispatch, scanner_errors, scanner_fields
from spectramr_io.contrast_signal import require_contrast
from spectramr_io.fat_pulse import with_fat_pulse
from spectramr_io.full_pulses import FullPulses, PulseStack, demodulated, refuse_beside, selective
from spectramr_io.gradient_gain import with_gradient_scale
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.reception import with_reception
from spectramr_io.tissue_maps import Slab, t2_prime_of

__all__ = ["play_flows", "play_slice", "play_volume", "slab_layout"]


def _layered(name: str, v: Any, shape: tuple[int, int, int], device: Any) -> Any:
    """A number, ``(h, w)`` or ``(L, h, w)`` map as float32 ``(L, h, w)``."""
    import torch

    if isinstance(v, torch.Tensor):
        if v.dtype != torch.float32 or v.device != device or v.shape not in (shape, shape[1:]):
            raise ValueError(f"play: {name} must be float32 on the maps' device, {shape} or one")
        return v.expand(shape)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise TypeError(f"play: {name} must be a number or a tensor, got {v!r}")
    return torch.full(shape, float(v), dtype=torch.float32, device=device)


def _coils(scanner: Any, maps: Any, shape: tuple, matrix: tuple, threads: int | None) -> Any:
    """``(coil, L, h, w)`` complex64."""
    import torch

    from spectramr_io.scanner_twin import object_coils

    c = scanner.coil_maps
    if isinstance(c, torch.Tensor) and c.ndim == 4:
        want = (int(scanner.n_coils), *shape)
        if tuple(c.shape) != want or c.dtype != torch.complex64 or c.device != maps.pd.device:
            raise ValueError(f"play: coil_maps must be complex64 of shape {want} on the device")
        if scanner.coil_seed is not None:
            raise ValueError("give coil_maps or coil_seed, not both")
        return c
    flat = object_coils(scanner, maps, matrix, threads)
    return flat[:, None].expand(-1, shape[0], -1, -1)


def _warp(bend: Any, where: Any, moves: Sequence[tuple[Any, Any]]) -> Any:
    """``(pose * 9, cell)`` of ``bend`` where the cells at ``where`` ``(3, h, w)`` mm are in each
    pose; the coils stay with the scanner, so their field follows the position."""
    import torch

    at = where.flatten(1)
    seen = [at.new_tensor(r) @ at + at.new_tensor(d)[:, None] for r, d in moves] or [at]
    return torch.cat([bend.block(p) for p in seen]).contiguous()


def _stack_player(method: str) -> Any:
    """The ``PLAY_METHODS`` entry ``method``."""
    from spectramr_io.scanner_tissue import play_stack_tissues

    players = {"cells": _play_stack, "tissues": play_stack_tissues}
    if method not in players:
        raise ValueError(f"play: method must be one of {sorted(players)}, got {method!r}")
    return players[method]


def _play_stack(
    seq: PulseqSequence,
    layers: Sequence[Any],
    scanner: Any,
    *,
    matrix: tuple[int, int],
    z_mm: Sequence[float],
    layer_mm: float,
    weight: float,
    scales: Any,
    voxel_z: tuple[int, int, float, float],
    noise_std_of: Any,
    noise_seed: int | None,
    t2_prime_ms: Any,
    min_amplitude: float,
    threads: int | None,
    coils: Any,
    pairs: Any = None,
    readouts: list[bool] | None = None,
    pulses: FullPulses | None = None,
) -> Any:
    """``voxel_z`` is ``(layers per voxel, nz, voxel_mm, centre_mm)`` of the stack's grid.
    ``pairs`` are ``(flip scales, mm)`` bins that the engine carries itself: they differ from the
    one layer in their flip angles, and stand for the two at that distance from it."""
    import numpy as np
    import torch

    from spectramr_io.scanner_twin import PLAY, Played, _convert, _object, _seed, _spread

    errors = scanner.errors or scanner_errors.ScannerErrors()
    layers = [scanner_errors.as_played(m, errors.fat_suppression) for m in layers]
    pd = layers[0].pd
    shape = (len(z_mm), *pd.shape)
    b0 = _layered("b0_hz", scanner.b0_hz, shape, pd.device)
    b1 = _layered("b1_scale", scanner.b1_scale, shape, pd.device)
    if t2_prime_ms is not None:
        t2_prime_ms = _layered("t2_prime_ms", t2_prime_ms, shape, pd.device)
    moves, of_excitation = scanner_errors.poses(errors.motion, seq)
    os = pd.shape[1] // matrix[1]
    gradients = {
        "gradient_delay_s": [v * 1e-6 for v in errors.gradient_delay_us],
        "eddy": [(a, t * 1e-3) for a, t in errors.eddy],
        "merge_per_m": errors.eddy_merge_per_m if any(a for a, _ in errors.eddy) else None,
    }
    bend = errors.gradient_nonlinearity
    bend = None if bend is None or bend.linear() else bend
    spread = _spread(scanner, pd, len(z_mm))
    stack = None
    if pulses is not None:
        stack = PulseStack(pulses, seq, layers, float(layers[0].field_t), of_excitation, z_mm)
    total, out = None, None
    worst: dict[str, Any] = {}
    for i, (maps, z) in enumerate(zip(layers, z_mm, strict=True)):
        tensors = _object(maps, replace(scanner, b0_hz=b0[i], b1_scale=b1[i], errors=None))
        layer_coils = coils[:, i]
        if moves or bend or stack:
            where = scanner_fields.positions(
                tuple(pd.shape), matrix, maps.fov_mm, offset_mm=z, device=pd.device
            )
        if moves:
            grid = (os, matrix, maps.fov_mm, *voxel_z)
            ri = torch.view_as_real(coils.resolve_conj().contiguous())
            seen_b0 = scanner_errors.moved_fields(b0[None], where, moves, grid)[:, 0]
            seen_b1 = scanner_errors.moved_fields(b1[None], where, moves, grid)[:, 0]
            seen = scanner_errors.moved_fields(ri.movedim(-1, 1).flatten(0, 1), where, moves, grid)
            seen = seen.unflatten(1, (-1, 2)).movedim(2, -1)
            layer_coils = torch.view_as_complex(seen.contiguous())
            # A pose at rest reads the fields as given, without the rounding of interpolation.
            still = [np.array_equal(r, np.eye(3)) and not d.any() for r, d in moves]
            if any(still):
                seen_b0[still] = b0[i]
                seen_b1[still] = b1[i]
                layer_coils[still] = coils[:, i]
            tensors[5] = seen_b0.flatten(0, 1).contiguous()
            tensors[6] = seen_b1.flatten(0, 1).contiguous()
            layer_coils = layer_coils.flatten(0, 1)
        if (factors := getattr(scanner, "factors", None)) is not None:
            own = factors if factors.ndim == 3 else factors[:, i]
            seen = layer_coils.unflatten(0, (len(moves) or 1, 1, -1))
            layer_coils = (seen * own[:, None]).flatten(0, 2)
        turned: dict[str, Any] = {}
        if stack:
            seen = [torch.as_tensor(r).to(where) for r, _ in moves]
            with dispatch.exact_products(where):
                seen = [
                    torch.einsum("ab,bhw->ahw", r, where) + torch.as_tensor(d).to(where)[:, None, None]
                    for r, (_, d) in zip(seen, moves, strict=True)
                ]
            at = torch.stack(seen) if moves else where[None]
            each = (t.unflatten(0, (len(at), -1)) for t in tensors[5:7])
            turned = {
                "spins": stack.of_layer(i, tensors[4], *each, at),
                "spin_of": stack.spin_of,
                "spin_flips": stack.flips(),
            }
        last = i == len(z_mm) - 1
        res = dispatch.op(
            PLAY,
            *tensors,
            coils=layer_coils.contiguous(),
            t2_prime=None if t2_prime_ms is None else t2_prime_ms[i].contiguous(),
            native_seq=seq.native,
            adc_known=bool(maps.adc_known),
            matrix=matrix,
            fov_mm=(float(maps.fov_mm[0]), float(maps.fov_mm[1])),
            slice_mm=float(layer_mm),
            field_t=float(maps.field_t),
            offset_mm=float(z),
            concomitant=scanner.b0_axis if scanner.concomitant else None,
            min_amplitude=float(min_amplitude),
            snr0=scanner.snr0_at_3t,
            noise_crossover_t=float(scanner.noise_crossover_t),
            noise_seed=_seed("noise_seed", noise_seed) if last else None,
            threads=threads,
            flip_scale=None if scales is None else [float(v) for v in scales[i]],
            poses=[[*r.reshape(-1), *(d * 1e-3)] for r, d in moves] or None,
            pose_of_excitation=of_excitation or None,
            weight=weight,
            previous=total,
            warp=_warp(bend, where, moves) if bend else None,
            noise_std=noise_std_of,
            layers=pairs,
            readouts=readouts,
            spread=spread if spread is None or spread.ndim == 3 else spread[:, i].contiguous(),
            **{**gradients, **turned},
        )
        total, out = res["signal"], res
        for name in {"states", "dropped", "merged"} & res.keys():
            worst[name] = max(worst.get(name, 0), res[name])
    out = {**out, **worst}
    if stack:
        out["signal"] = demodulated(
            seq, out["signal"], out["t_s"], out["samples"], float(layers[0].field_t)
        )
    return _convert(Played(**out), scanner)


def play_slice(
    seq: PulseqSequence,
    maps: Any,
    scanner: Any,
    *,
    matrix: tuple[int, int],
    noise_seed: int | None,
    t2_prime_ms: Any,
    offset_mm: float,
    min_amplitude: float,
    readouts: list[bool] | None,
    threads: int | None,
    method: str = "cells",
    densities: Any = None,
    states: Sequence[Any] = (),
    pulses: FullPulses | None = None,
) -> Any:
    """``play`` of one slice under ``scanner.errors``. ``densities`` as in ``scanner_tissue``. ``states`` are
    played together in place of ``maps``, the first of them (``scanner_states``)."""
    import numpy as np

    errors = scanner.errors or scanner_errors.ScannerErrors()
    if errors.motion is not None:
        table = scanner_errors._pose_table(errors.motion)
        if table[:, [2, 3, 4]].any():
            raise ValueError(
                "play: a 2-D slice cannot move out of its plane (translation z, rotation x, y); "
                "use play_volume"
            )
    if densities is not None and method != "tissues":
        raise ValueError("play: densities are served by method 'tissues' alone")
    given = {} if densities is None else {"densities": densities}
    coils = _coils(scanner, maps, (1, *maps.pd.shape), matrix, threads)
    bins = 1 if errors.slice_profile == "uniform" else errors.slice_bins
    width = float(maps.slice_mm) * (1.0 if bins == 1 else errors.slice_extent)
    through = pulses is not None and selective(seq)
    if through:
        bins, width = pulses.slice_bins, float(maps.slice_mm) * pulses.slice_extent
    dz = width / bins
    rel = (np.arange(bins) + 0.5) * dz - 0.5 * width
    scales = None
    if errors.slice_profile != "uniform":
        scales = scanner_errors.profile_scales(seq, errors.slice_profile, rel)
        excite = [excites for excites, _ in _native.sequence_pulse_roles(seq.native)]
        keep = (np.abs(scales[:, excite]) > 1e-4).any(axis=1)
        rel, scales = rel[keep], scales[keep]
    z = [float(offset_mm + v) for v in rel]
    bins_of = None
    # A symmetric pulse flips the layers at +-z alike, and without a concomitant field they differ
    # in the kz phase alone: one run of the engine carries every such pair.
    bend = errors.gradient_nonlinearity
    if scales is not None and not scanner.concomitant and (bend is None or bend.linear()):
        symmetric = np.allclose(scales, scales[::-1], rtol=0.0, atol=1e-9)
        if symmetric and np.allclose(rel, -rel[::-1]):
            upper = rel > -0.25 * dz
            bins_of = [
                ([float(f) for f in row], float(v) if v > 0.25 * dz else 0.0)
                for v, row in zip(rel[upper], scales[upper], strict=True)
            ]
            z, scales = [float(offset_mm)], None
    one = len(z)
    b = [_layered(n, getattr(scanner, n), (1, *maps.pd.shape), maps.pd.device)[0]
         for n in ("b0_hz", "b1_scale")]  # fmt: skip
    flat = replace(scanner, b0_hz=b[0], b1_scale=b[1])
    if states and one > 1:
        raise ValueError("play: states of a slice whose profile is not symmetric are not in it")
    more: dict[str, Any] = {"states": True} if states else {}
    if pulses is not None:
        more["pulses"] = pulses
    return _stack_player(method)(
        seq,
        list(states) or [maps] * one,
        flat,
        matrix=matrix,
        z_mm=z,
        layer_mm=dz,
        weight=dz / float(maps.slice_mm) if through or errors.slice_profile != "uniform" else 1.0,
        scales=scales,
        # One layer of the field grid: a 2-D field is uniform through the slice.
        voxel_z=(1, 1, 1.0, float(offset_mm)),
        noise_std_of=None if bins == 1 else _noise_std(seq, maps, scanner, matrix, maps.slice_mm),
        noise_seed=noise_seed,
        t2_prime_ms=t2_prime_ms,
        min_amplitude=min_amplitude,
        threads=threads,
        coils=coils.expand(-1, one, -1, -1),
        pairs=bins_of,
        readouts=readouts,
        **given,
        **more,
    )


def _noise_std(seq: Any, maps: Any, scanner: Any, matrix: tuple, voxel_z_mm: float) -> Any:
    """``scan``'s level for an acquisition of the whole matrix, ``(ny, nx)`` or ``(nz, ny, nx)``."""
    ny, nx = matrix[-2:]
    voxel = maps.fov_mm[0] / ny * maps.fov_mm[1] / nx * voxel_z_mm
    gain = _native.scanner_snr_gain(float(maps.field_t), float(scanner.noise_crossover_t))
    count = math.prod(matrix)
    return [scanner.snr0_at_3t * gain * voxel, count]


def slab_layout(
    seq: PulseqSequence,
    layers: Sequence[Any],
    scanner: Any,
    matrix: tuple,
    slab_mm: float,
    offset_mm: float,
) -> tuple[list, int, float, list[float], Any]:
    """``(layers, layers per voxel, voxel_mm, z of each layer in mm, flip scales or None)`` of a slab
    of ``matrix[0]`` voxels, checked. The arguments are those of ``play_volume``."""
    if not isinstance(seq, PulseqSequence):
        raise TypeError(f"seq must be a PulseqSequence, got {type(seq).__name__}")
    if isinstance(layers, Slab) and "pools" in layers.record:
        raise ValueError(
            "volume: this Slab holds pools of one slice, not slices; scan the volume of each pool and "
            "average the k-space"
        )
    layers, nz = list(layers.layers if isinstance(layers, Slab) else layers), matrix[0]
    if not layers or len(layers) % nz:
        raise ValueError(f"volume: {len(layers)} layers are not a whole number per {nz} voxels")
    for m in layers:
        require_contrast(m, seq)
    first = layers[0]
    for name in ("adc_known", "field_t", "fov_mm", "slice_mm"):
        if len({getattr(m, name) for m in layers}) > 1:
            raise ValueError(f"volume: the layers differ in {name}")
    if any(getattr(m, "flow", None) is not None for m in layers):
        raise ValueError("volume: maps.flow is of one slice; give the flow of a slab as flow=")
    if len({(m.pd.shape, m.pd.device) for m in layers}) > 1:
        raise ValueError("volume: the layers differ in shape or device")
    dz = float(first.slice_mm)
    if not math.isclose(dz * len(layers), float(slab_mm), rel_tol=1e-6):
        raise ValueError(f"volume: {len(layers)} layers of {dz} mm are not {slab_mm} mm")
    per, voxel = len(layers) // nz, float(slab_mm) / nz
    z = [offset_mm + ((i + 0.5) / per - nz // 2 - 0.5) * voxel for i in range(len(layers))]
    errors, scales = scanner.errors, None
    if errors is not None and errors.slice_profile != "uniform":
        if errors.motion is not None and scanner_errors._pose_table(errors.motion)[:, 2:5].any():
            raise ValueError("volume: a slab profile with through-plane motion is not modelled")
        rel = [v - offset_mm for v in z]
        scales = scanner_errors.profile_scales(seq, errors.slice_profile, rel)
    return layers, per, voxel, z, scales


@with_gradient_scale
@with_reception("signal")
@with_fat_pulse("signal")
def play_volume(
    seq: PulseqSequence,
    layers: Sequence[Any],
    scanner: Any,
    *,
    matrix: tuple[int, int, int],
    slab_mm: float,
    noise_seed: int | None,
    t2_prime_ms: Any = None,
    offset_mm: float = 0.0,
    min_amplitude: float = 1e-4,
    lines: Sequence[int] | None = None,
    method: str = "cells",
    threads: int | None = None,
    flow: Any = None,
    pulses: FullPulses | None = None,
    physics: Any = None,
) -> Any:
    """Play ``seq``, whose z gradients encode, through a stack of ``layers`` of tissue maps for an
    image of ``matrix`` ``(nz, ny, nx)`` over a slab of ``slab_mm``.

    ``layers`` run along z, a whole number per voxel, each ``slice_mm`` thick; layer ``l`` of
    ``L`` lies where voxel ``n // 2`` of ``nz`` is centred at ``offset_mm``. ``b0_hz``,
    ``b1_scale`` and ``t2_prime_ms`` may be ``(L, h, w)`` and ``coil_maps``
    ``(coil, L, h, w)``. The signal is scaled for an orthonormal 3-D transform, and the noise is
    that of the whole acquisition with the voxel ``slab_mm / nz`` thick. ``lines`` picks readouts in
    play order: only they are sampled and returned, without noise. ``method`` is that of ``play``.
    ``flow`` (``volume_flow.VolumeFlow``) makes blood of the layers move (``scanner_flow``).
    ``pulses`` is that of ``play``: the slices that a sequence without partitions excites in the stack are
    then those of its pulses, for a ``matrix`` of ``nz = 1``. ``physics`` is that of ``play``, its ``pools`` one per layer.
    Returns a ``Played``.
    """
    nz, ny, nx = matrix = tuple(int(n) for n in matrix)
    stack = layers.layers if isinstance(layers, Slab) else layers
    if physics is None and any(getattr(m, "diffusion", None) is not None for m in stack):
        from spectramr_io.spin_compartments import tensor_physics

        physics = tensor_physics(stack)
    if physics is not None:
        from spectramr_io.spin_play import refuse, spin_stack

        if refuse(physics, scanner, method, pulses, ()).active() and flow is not None:
            raise ValueError("volume: SpinPhysics does not serve the VolumeFlow of flow=")
    if pulses is not None:
        refuse_beside(scanner, method, flow)
    if flow is not None:
        return play_flows(
            seq, layers, scanner, [flow], [noise_seed], matrix=matrix, slab_mm=slab_mm,
            t2_prime_ms=t2_prime_ms, offset_mm=offset_mm, min_amplitude=min_amplitude, lines=lines,
            method=method, threads=threads,
        )[0]  # fmt: skip
    layers, per, voxel, z, scales = slab_layout(seq, layers, scanner, matrix, slab_mm, offset_mm)
    t2_prime_ms = t2_prime_of(layers, t2_prime_ms)
    first = layers[0]
    dz = float(first.slice_mm)
    shape = (len(layers), *first.pd.shape)
    if physics is not None and physics.active():
        out = spin_stack(
            seq, layers, scanner if lines is None else replace(scanner, digitiser=None), physics, matrix=(ny, nx),
            z_mm=z, bins_mm=[0.0], layer_mm=dz, weight=dz / voxel / math.sqrt(nz), voxel_z=(per, nz, voxel, float(offset_mm)),
            centre_mm=float(offset_mm), noise_std_of=_noise_std(seq, first, scanner, matrix, voxel), noise_seed=noise_seed,
            t2_prime_ms=t2_prime_ms, min_amplitude=min_amplitude, threads=threads, pulses=pulses, volume=True,
            coils=_coils(scanner, first, shape, (ny, nx), threads), readouts=_taken(seq, lines, noise_seed),
        )  # fmt: skip
        return out if lines is None else _only(out, lines, scanner)
    out = _stack_player(method)(
        seq,
        layers,
        scanner if lines is None else replace(scanner, digitiser=None),
        matrix=(ny, nx),
        z_mm=z,
        layer_mm=dz,
        weight=dz / voxel / math.sqrt(nz),
        scales=scales,
        voxel_z=(per, nz, voxel, float(offset_mm)),
        noise_std_of=_noise_std(seq, first, scanner, matrix, voxel),
        noise_seed=noise_seed,
        t2_prime_ms=t2_prime_ms,
        min_amplitude=min_amplitude,
        threads=threads,
        coils=_coils(scanner, first, shape, (ny, nx), threads),
        readouts=_taken(seq, lines, noise_seed),
        **({} if pulses is None else {"pulses": pulses}),
    )
    return out if lines is None else _only(out, lines, scanner)


def play_flows(
    seq: PulseqSequence, layers: Sequence[Any], scanner: Any, flows: Sequence[Any],
    noise_seeds: Sequence[int | None], *, matrix: tuple[int, int, int], slab_mm: float,
    offset_mm: float = 0.0, lines: Sequence[int] | None = None, threads: int | None = None,
    **play: Any,
) -> list[Any]:  # fmt: skip
    """``play_volume`` for each of ``flows``, which share their cells, such as the heart phases of a
    gated scan, with one play of the object at rest."""
    from spectramr_io.scanner_flow import check_flow, played_frames

    if lines is not None and any(s is not None for s in noise_seeds):
        raise ValueError("volume: the noise is that of a whole scan; add it after the lines")
    stack, _, voxel, _, _ = slab_layout(seq, layers, scanner, matrix, slab_mm, offset_mm)
    check_flow(seq, stack, scanner, flows, voxel)
    run = partial(
        play_volume, matrix=matrix, slab_mm=slab_mm, offset_mm=offset_mm, lines=lines,
        threads=threads, **play,
    )  # fmt: skip
    coils = _coils(scanner, stack[0], (len(stack), *stack[0].pd.shape), matrix[1:], threads)
    return played_frames(
        run, seq, stack, scanner, flows, noise_seeds, coils=coils, lines=lines, threads=threads
    )


def _taken(seq: PulseqSequence, lines: Sequence[int] | None, noise_seed: int | None) -> Any:
    """One bool per readout, or None for all of them."""
    if lines is None:
        return None
    if noise_seed is not None:
        raise ValueError("volume: the noise is that of a whole scan; add it after the lines")
    count = len(seq.timeline())
    if not len(lines) or min(lines) < 0 or max(lines) >= count:
        raise ValueError(f"volume: lines must be indices of the {count} readouts")
    chosen = {int(i) for i in lines}
    return [i in chosen for i in range(count)]


def _only(out: Any, lines: Sequence[int], scanner: Any) -> Any:
    """The readouts ``lines`` of ``out``, whose samples are all of one length."""
    import numpy as np
    import torch

    from spectramr_io.scanner_twin import _convert

    pick, n = np.asarray(lines, dtype=np.int64), out.samples[0]
    rows = torch.from_numpy(pick).to(out.signal.device)
    host = {
        name: np.asarray(value)
        .reshape(-1, n, *np.shape(value)[1:])[pick]
        .reshape(-1, *np.shape(value)[1:])
        for name in ("k", "t_s", "k_played")
        if (value := getattr(out, name)) is not None
    }
    out = replace(
        out, signal=out.signal.unflatten(1, (-1, n))[:, rows].flatten(1), samples=[n] * len(pick),
        noise_std=np.asarray(out.noise_std)[pick], **host,
    )  # fmt: skip
    return _convert(out, scanner)
