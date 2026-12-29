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

from spectramr_io import (
    _native,
    dispatch,
    scanner_closed_echo,
    scanner_echo_lines,
    scanner_errors,
    scanner_lines,
)  # fmt: skip
from spectramr_io.eddy_order import for_lines
from spectramr_io.fat_pulse import with_fat_pulse
from spectramr_io.gradient_gain import with_gradient_scale
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.reception import with_reception
from spectramr_io.scanner_at_rest import at_rest
from spectramr_io.scanner_line_terms import active_terms
from spectramr_io.scanner_sequence import kept_lines, read_cartesian, refuse
from spectramr_io.tissue_maps import t2_prime_of

__all__ = ["noisy", "scan_flows", "scan_volume"]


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
    encodings: Any = None,
) -> tuple[Any, dict, float, tuple[int, float]]:
    """``((coil, line, nx) k-space, what read_cartesian found, noise level of a sample, (transforms,
    error) of scanner_lines)``."""
    from spectramr_io.scanner_twin import _spread
    from spectramr_io.scanner_volume import _layered

    if not isinstance(seq, PulseqSequence):
        raise TypeError(f"seq must be a PulseqSequence, got {type(seq).__name__}")
    ideal_spoiling = ideal_spoiling or seq.ideal_spoiling
    errors = scanner.errors or scanner_errors.ScannerErrors()
    first = layers[0]
    if float(scanner.field_t) != float(first.field_t):
        raise ValueError(
            f"closed form: scanner.field_t {scanner.field_t} differs from maps.field_t {first.field_t}"
        )
    faded: dict[int, Any] = {}
    for m in layers:
        if id(m) not in faded:
            faded[id(m)] = scanner_errors.as_played(m, errors.fat_suppression)
    layers = [faded[id(m)] for m in layers]
    pd = first.pd
    shape = (len(layers), *pd.shape)
    b0 = _layered("b0_hz", scanner.b0_hz, shape, pd.device)
    b1 = _layered("b1_scale", scanner.b1_scale, shape, pd.device)
    if t2_prime_ms is not None:
        t2_prime_ms = _layered("t2_prime_ms", t2_prime_ms, shape, pd.device)
    known = bool(first.adc_known)
    if scanner_closed_echo.is_echo_train(seq):
        scanner_echo_lines.check_train_errors(scanner)
        a = scanner_closed_echo.read_echo_train(seq, first.field_t, voxel_mm)
        amplitude = scanner_closed_echo.echo_amplitudes(a, known, ideal_spoiling)
    else:
        a, amplitude = read_cartesian(seq, first.field_t, voxel_mm), None
    a = kept_lines(a, lines)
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
        kspace, terms, error = scanner_lines.played_kspace(
            seq, a, layers, (coils, b0, b1), scanner, **given, amplitude=amplitude
        )
        found = (terms, error)
    else:

        def scan(reads: list[dict]) -> list[Any]:
            return at_rest(
                reads, layers, (coils, b0, b1), spread=spread, amplitude=amplitude, **given
            )

        def read(s: Any, some: Any) -> dict:
            return kept_lines(read_cartesian(s, first.field_t, voxel_mm), some)

        if encodings is None or amplitude is not None:
            kspace = scan([a])[0]
        else:
            kspace = encodings.of(seq, a, read, scan)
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
    return kspace if moved is None else moved, a, gain, found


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


@with_gradient_scale
@with_reception("signal")
@with_fat_pulse("signal")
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
    ``ideal_spoiling=True``, here or in ``read_pulseq``, gives it the signal of a perfectly spoiled one, which is not what a
    played or measured sequence does. A fast spin echo drops the longitudinal orders between its repetitions: up to 9 %
    of k-space at 90 degree refocusing and TR = T1 / 3, below 0.1 % from TR = 3 T1; use ``play_volume`` there. ``flow`` is that of ``play_volume``, of a gradient echo.
    """
    return _volumes(
        seq, layers, scanner, [flow], [noise_seed], matrix=matrix, slab_mm=slab_mm,
        t2_prime_ms=t2_prime_ms, offset_mm=offset_mm, threads=threads,
        ideal_spoiling=ideal_spoiling, lines=lines,
    )[0]  # fmt: skip


def scan_flows(
    seq: PulseqSequence, layers: Sequence[Any], scanner: Any, flows: Sequence[Any],
    noise_seeds: Sequence[int | None], *, encodings: Any = None, **scan: Any,
) -> list[Any]:  # fmt: skip
    """``scan_volume`` for each of ``flows``, which share their cells, such as the heart phases of a
    gated scan. The object at rest is scanned once, for all of ``encodings``
    (``scanner_at_rest.Encodings``) if ``seq`` is one of them."""
    return _volumes(seq, layers, scanner, flows, noise_seeds, encodings=encodings, **scan)


def _volumes(
    seq: PulseqSequence, layers: Sequence[Any], scanner: Any, flows: Sequence[Any],
    noise_seeds: Sequence[int | None], *, matrix: tuple[int, int, int], slab_mm: float,
    t2_prime_ms: Any = None, offset_mm: float = 0.0, threads: int | None = None,
    ideal_spoiling: bool = False, lines: Sequence[int] | None = None, encodings: Any = None,
) -> list[Any]:  # fmt: skip
    """``scan_volume`` for each of ``flows``; ``[None]`` is the object at rest."""
    import numpy as np

    from spectramr_io.scanner_twin import Played, _convert
    from spectramr_io.scanner_volume import _coils, _noise_std, slab_layout

    if not isinstance(ideal_spoiling, bool):
        raise TypeError(f"scan_volume: ideal_spoiling must be a bool, got {ideal_spoiling!r}")
    if lines is not None and any(seed is not None for seed in noise_seeds):
        raise ValueError("scan_volume: the noise is that of a whole scan; add it after the lines")
    scanner = for_lines(scanner)
    nz, ny, nx = matrix = tuple(int(n) for n in matrix)
    layers, _, voxel, z, scales = slab_layout(seq, layers, scanner, matrix, slab_mm, offset_mm)
    t2_prime_ms = t2_prime_of(layers, t2_prime_ms)
    first = layers[0]
    dz = float(first.slice_mm)
    flowing = [f for f in flows if f is not None]
    if flowing:
        from spectramr_io.scanner_flow import check_flow

        if scanner.errors is not None and (names := active_terms(scanner.errors)):
            raise ValueError(f"scan_volume: {', '.join(names)} with flowing blood is not modelled")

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
        encodings=encodings,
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
