"""The closed form of a spoiled Cartesian acquisition: the magnetisation of every cell from the
repetition's recursion, then a readout sum over x and one matrix transform each over y and z.

Served: spin echo and spoiled gradient echo, one readout per excitation, constant flip angles,
TE and TR, lines in any order, a 3-D matrix (``scan_volume``) or a 2-D slice with a slice profile
(``scan``, through ``scanner_closed_slice``), and in ``scan_volume`` the fast spin echo of ``scanner_closed_echo``. Transverse
magnetisation is assumed gone at the next excitation, so it agrees with the sequence engine as far
as ``exp(-TR/T2)`` is small; anything else is refused by name. A volume with gradient errors, motion
or concomitant fields goes through ``scanner_lines``; a slice or an echo train with them is refused.
The result is SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from spectramr_io import _native, dispatch, scanner_closed_echo, scanner_errors, scanner_lines
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.scanner_sequence import echo_amplitude, read_cartesian, refuse, refuse_unsteady
from spectramr_io.tissue_maps import t2_prime_of

__all__ = ["noisy", "scan_flows", "scan_volume"]


def _kspace(
    a: dict,
    layers: Sequence[Any],
    fields: tuple[Any, Any, Any],
    *,
    matrix: tuple[int, int],
    z_mm: Sequence[float],
    layer_mm: float,
    weight: float,
    scales: Any,
    t2_prime: Any,
    spread: Any,
    adc_known: bool,
    ideal_spoiling: bool,
    amplitude: Any = None,
) -> Any:
    """``(coil, line, nx)``. Of an echo train ``amplitude(i, maps, b1)`` gives layer ``i``'s
    ``(echo, h, w)``, and ``a["echo"]`` the echo of every line. ``fields`` is
    ``(coils (coil, L, h, w), b0, b1)`` over the layers. Layers that are one object (a slice
    profile's bins) are summed before the transform."""
    import numpy as np
    import torch

    coils, b0, b1 = fields
    device = coils.device
    ny, nx = matrix
    _, count, h, w = coils.shape
    os = w // nx
    fov = layers[0].fov_mm

    def on(values: Any) -> Any:
        return torch.as_tensor(np.asarray(values, dtype=np.float64), device=device)

    def position(n_cells: int, n: int, length_mm: float) -> Any:
        j = torch.arange(n_cells, dtype=torch.float64, device=device)
        return ((j + 0.5) / os - n // 2 - 0.5) / n * length_mm * 1e-3

    x, y = position(w, nx, fov[1]), position(h, ny, fov[0])
    kx = on(a["kx"])
    ky_of, iy = np.unique(np.round(a["ky"], 6), return_inverse=True)
    kz_of, iz = np.unique(np.round(a["kz"], 6), return_inverse=True)
    ky, kz = on(ky_of), on(kz_of)

    def band(k: Any, cells: int, length_mm: float) -> Any:
        return (k.abs() <= 0.5 * cells / (length_mm * 1e-3) * (1.0 + 1e-9)).double()

    def phasor(turns: Any) -> Any:
        angle = (-2.0 * math.pi * (turns - turns.round())).float()
        return torch.polar(torch.ones_like(angle), angle)

    ex = phasor(x[:, None] * kx) * band(kx, w, fov[1]).float()
    ey = phasor(ky[:, None] * y) * band(ky, h, fov[0]).float()[:, None]
    depth = torch.sinc(kz * layer_mm * 1e-3) * weight
    ez = phasor(kz[:, None] * on(z_mm) * 1e-3) * depth.float()[:, None]
    t, dephasing = on(a["t"]), on(a["dephasing"])

    shared = amplitude is None and all(m is layers[0] for m in layers)
    at_y, at_z = torch.as_tensor(iy, device=device), torch.as_tensor(iz, device=device)
    train = None if amplitude is None else torch.as_tensor(a["echo"], device=device)
    out, checks = None, []
    for group in [range(count)] if shared else [[i] for i in range(count)]:
        maps, i = layers[group[0]], group[0]
        if amplitude is None:
            amp = torch.stack(
                [
                    echo_amplitude(a, maps, b1[j], scales[j], adc_known, ideal_spoiling, checks)
                    for j in group
                ]
            )
        else:
            amp = amplitude(i, maps, b1[i])
        amp = amp.to(torch.complex64)
        # The layers of a group share the readout sum, so their kz weights go in ahead of it; a
        # layer on its own takes one readout sum, and its weights go on afterwards.
        many = len(group) > 1
        if many:
            amp = torch.einsum("zl,lhw->zhw", ez[:, list(group)], amp)
        occupied = maps.pd > 0
        t2 = torch.where(occupied, maps.t2_ms, 1.0) * 1e-3
        rate = t.float() / t2[..., None]
        if t2_prime is not None:
            rate = rate + dephasing.float().abs() / (t2_prime[i][..., None] * 1e-3)
        f = b0[i] + maps.ppm * (42.577 * float(maps.field_t))
        # exp(-rate - 2 pi i f tau) ex: a few hundred turns at most, which float32 holds to 1e-5.
        angle = (-2.0 * math.pi) * (f[..., None] * dephasing.float())
        time = torch.polar(torch.exp(-rate), angle) * ex
        if spread is not None:
            # The mean phase factor of the spread across the voxel along x, y and z.
            width = spread[:, i] if spread.ndim == 4 else spread
            time = time * torch.sinc(width.permute(1, 2, 0)[..., None] * dephasing.float()).prod(2)
        time = torch.where(occupied[..., None], time, 0.0)
        # The readout sum of every row, (kz or 1, h, coil, nx).
        coil = coils[:, i].permute(1, 0, 2)  # (h, coil, w)
        if train is None:
            g = torch.stack([torch.bmm(coil * z[:, None], time) for z in amp])
        else:  # every echo of a train in one product
            seen = coil[:, None] * amp.permute(1, 0, 2)[:, :, None]
            g = torch.bmm(seen.flatten(1, 2), time).unflatten(1, (len(amp), -1)).movedim(1, 0)
        part = torch.einsum("yh,zhcn->zycn", ey, g)
        if train is not None:  # one line each, of its own echo
            part = part[train, at_y] * ez[at_z, i, None, None]
        elif not many:
            part = ez[:, i, None, None, None] * part
        out = part if out is None else out + part
    if amplitude is None:
        refuse_unsteady(checks)
    pick = out if train is not None else out[at_z, at_y]
    turn = on(a["phase"])
    pick = pick * torch.polar(torch.ones_like(turn), turn).to(torch.complex64)[:, None, None]
    return pick.permute(1, 0, 2).contiguous() * (1.0 / (os * os * math.sqrt(ny * nx)))


def _run(
    seq: PulseqSequence,
    layers: Sequence[Any],
    scanner: Any,
    *,
    matrix: tuple[int, int],
    z_mm: Sequence[float],
    layer_mm: float,
    voxel_mm: float,
    weight: float,
    scales: Any,
    coils: Any,
    noise: tuple[float, int],
    noise_seed: int | None,
    t2_prime_ms: Any,
    threads: int | None,
    ideal_spoiling: bool = False,
    lines: Sequence[int] | None = None,
    flows: Sequence[Any] = (),
) -> tuple[Any, dict, float, tuple[int, float]]:
    """``((coil, line, nx) k-space, what read_cartesian found, noise level of a sample, (transforms,
    error) of scanner_lines)``."""
    from spectramr_io.scanner_twin import _spread
    from spectramr_io.scanner_volume import _layered

    if not isinstance(seq, PulseqSequence):
        raise TypeError(f"seq must be a PulseqSequence, got {type(seq).__name__}")
    errors = scanner.errors or scanner_errors.ScannerErrors()
    first = layers[0]
    if float(scanner.field_t) != float(first.field_t):
        raise ValueError(
            f"closed form: scanner.field_t {scanner.field_t} differs from maps.field_t {first.field_t}"
        )
    faded: dict[int, Any] = {}
    for m in layers:
        if id(m) not in faded:
            faded[id(m)] = scanner_errors.fat_suppressed(m, errors.fat_suppression)
    layers = [faded[id(m)] for m in layers]
    pd = first.pd
    shape = (len(layers), *pd.shape)
    b0 = _layered("b0_hz", scanner.b0_hz, shape, pd.device)
    b1 = _layered("b1_scale", scanner.b1_scale, shape, pd.device)
    if t2_prime_ms is not None:
        t2_prime_ms = _layered("t2_prime_ms", t2_prime_ms, shape, pd.device)
    known = bool(first.adc_known)
    if scanner_closed_echo.is_echo_train(seq):
        scanner_closed_echo.check_scanner(scanner)
        a = scanner_closed_echo.read_echo_train(seq, first.field_t, voxel_mm)
        amplitude = scanner_closed_echo.echo_amplitudes(a, known, ideal_spoiling)
    else:
        a, amplitude = read_cartesian(seq, first.field_t, voxel_mm), None
    a = scanner_lines.kept_lines(a, lines)
    b_max = a["b"]
    if b_max > 100.0 and not known:
        raise ValueError(
            f"closed form: b = {b_max:.0f} s/mm^2 needs an ADC map, and maps.adc_known is false"
        )
    nx = len(a["kx"])
    if pd.shape[1] % matrix[1] or nx != matrix[1]:
        raise ValueError(f"closed form: {nx} readout samples do not match the matrix {matrix}")
    if scales is None:
        scales = [[1.0, 1.0]] * len(layers)
    else:
        roles = _native.sequence_pulse_roles(seq.native)
        exc = next(i for i, (excites, _) in enumerate(roles) if excites)
        ref = next((i for i, (_, refocuses) in enumerate(roles) if refocuses), exc)
        scales = [[float(row[exc]), float(row[ref])] for row in scales]
    given = {
        "matrix": matrix, "z_mm": z_mm, "layer_mm": layer_mm, "weight": weight, "scales": scales,
        "t2_prime": t2_prime_ms, "adc_known": known, "ideal_spoiling": ideal_spoiling,
    }  # fmt: skip
    spread = _spread(scanner, pd, len(layers))
    found = (0, 0.0)
    if _per_line(scanner):
        if spread is not None:
            raise refuse("b0_spread_hz with gradient errors, motion or concomitant fields")
        kspace, *found = scanner_lines.played_kspace(
            seq, a, layers, (coils, b0, b1), scanner, **given
        )
    else:
        kspace = _kspace(a, layers, (coils, b0, b1), spread=spread, amplitude=amplitude, **given)
    moved = None
    if flows:
        from spectramr_io.scanner_flow import closed_changes

        moved = closed_changes(
            seq, a, layers, (coils, b0, b1), scanner, flows, spread=spread,
            per_line=_per_line(scanner), **given,
        )  # fmt: skip
        moved = [kspace + change for change in moved]
    level, size = noise
    gain = 1.0 / (level * math.sqrt(size * a["dwell"]))
    if noise_seed is not None:
        kspace = noisy(kspace.flatten(1), gain, noise_seed, threads).reshape(kspace.shape)
    return kspace if moved is None else moved, a, gain, tuple(found)


def _per_line(scanner: Any) -> bool:
    """Whether the lines of a scan differ in more than their place in k-space."""
    errors = scanner.errors or scanner_errors.ScannerErrors()
    return bool(scanner.concomitant) or any(n != "slice_profile" for n in errors.beyond_scan())


def noisy(signal: Any, std: float, seed: int, threads: int | None) -> Any:
    """``(coil, sample)`` ``signal`` with the noise of one scan, of level ``std``."""
    import torch

    from spectramr_io.scanner_twin import _seed

    level = torch.full((signal.shape[1],), std, dtype=torch.float32, device=signal.device)
    return dispatch.op(
        "scanner_twin:noise", signal, level, seed=_seed("noise_seed", seed), threads=threads
    )


def scan_volume(
    seq: PulseqSequence,
    layers: Sequence[Any],
    scanner: Any,
    *,
    matrix: tuple[int, int, int],
    slab_mm: float,
    noise_seed: int | None,
    t2_prime_ms: Any = None,
    offset_mm: float = 0.0,
    threads: int | None = None,
    ideal_spoiling: bool = False,
    lines: Sequence[int] | None = None,
    flow: Any = None,
) -> Any:
    """``play_volume`` in closed form: the same arguments, and a ``Played`` of the same samples.

    The maps' device picks the backend; the transform is torch's. ``lines`` picks readouts, in play
    order; only they are computed and returned. With gradient errors, motion or concomitant fields
    ``states`` is the number of transforms ``scanner_lines`` took and ``dropped`` their relative
    error; otherwise both are 0.
    A sequence whose transverse magnetisation survives its TR is refused (a short-TR gradient echo);
    ``ideal_spoiling=True`` gives it the signal of a perfectly spoiled one, which is not what a
    played or measured sequence does. ``flow`` is that of ``play_volume``, of a gradient echo.
    """
    return _volumes(
        seq, layers, scanner, [flow], [noise_seed], matrix=matrix, slab_mm=slab_mm,
        t2_prime_ms=t2_prime_ms, offset_mm=offset_mm, threads=threads,
        ideal_spoiling=ideal_spoiling, lines=lines,
    )[0]  # fmt: skip


def scan_flows(
    seq: PulseqSequence, layers: Sequence[Any], scanner: Any, flows: Sequence[Any],
    noise_seeds: Sequence[int | None], **scan: Any,
) -> list[Any]:  # fmt: skip
    """``scan_volume`` for each of ``flows``, which share their cells, such as the heart phases of a
    gated scan. The object at rest is scanned once."""
    return _volumes(seq, layers, scanner, flows, noise_seeds, **scan)


def _volumes(
    seq: PulseqSequence, layers: Sequence[Any], scanner: Any, flows: Sequence[Any],
    noise_seeds: Sequence[int | None], *, matrix: tuple[int, int, int], slab_mm: float,
    t2_prime_ms: Any = None, offset_mm: float = 0.0, threads: int | None = None,
    ideal_spoiling: bool = False, lines: Sequence[int] | None = None,
) -> list[Any]:  # fmt: skip
    """``scan_volume`` for each of ``flows``; ``[None]`` is the object at rest."""
    import numpy as np

    from spectramr_io.scanner_twin import Played, _convert
    from spectramr_io.scanner_volume import _coils, _noise_std, slab_layout

    if not isinstance(ideal_spoiling, bool):
        raise TypeError(f"scan_volume: ideal_spoiling must be a bool, got {ideal_spoiling!r}")
    if lines is not None and any(seed is not None for seed in noise_seeds):
        raise ValueError("scan_volume: the noise is that of a whole scan; add it after the lines")
    nz, ny, nx = matrix = tuple(int(n) for n in matrix)
    layers, _, voxel, z, scales = slab_layout(seq, layers, scanner, matrix, slab_mm, offset_mm)
    t2_prime_ms = t2_prime_of(layers, t2_prime_ms)
    first = layers[0]
    dz = float(first.slice_mm)
    flowing = [f for f in flows if f is not None]
    if flowing:
        from spectramr_io.scanner_flow import check_flow

        if len(flowing) != len(flows) or len(flows) != len(noise_seeds):
            raise ValueError("scan_flows: give a flow and a noise seed (or None) for every scan")
        check_flow(seq, layers, scanner, flowing, voxel)
    coils = _coils(scanner, first, (len(layers), *first.pd.shape), (ny, nx), threads)
    kspace, a, std, (states, dropped) = _run(
        seq, layers, scanner, matrix=(ny, nx), z_mm=z, layer_mm=dz, voxel_mm=voxel,
        weight=dz / voxel / math.sqrt(nz), scales=scales, coils=coils,
        noise=tuple(_noise_std(seq, first, scanner, matrix, voxel)),
        noise_seed=None, t2_prime_ms=t2_prime_ms, threads=threads,
        ideal_spoiling=ideal_spoiling, lines=lines, flows=flowing,
    )  # fmt: skip
    readouts, scans = len(a["phase"]), []
    for one, seed in zip(kspace if flowing else [kspace], noise_seeds, strict=True):
        signal = one.flatten(1)
        out = Played(
            signal=signal if seed is None else noisy(signal, std, seed, threads),
            k=a["k"],
            t_s=a["t_s"],
            samples=[nx] * readouts,
            noise_std=np.full(readouts, std),
            states=states,
            dropped=dropped,
        )
        scans.append(_convert(out, scanner))
    return scans
