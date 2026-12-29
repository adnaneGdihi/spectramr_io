"""``scanner_closed`` for ``scan`` of one 2-D slice with a slice profile. SIMULATED data."""

from __future__ import annotations

from typing import Any

from spectramr_io import _native, scanner_errors
from spectramr_io.eddy_order import for_lines
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.scanner_closed import _per_line, _run, noisy
from spectramr_io.scanner_sequence import refuse
from spectramr_io.tissue_maps import t2_prime_of

__all__ = ["scan_slice"]


def _pixels_of(scanner: Any, maps: Any, matrix: tuple, os: int, threads: int | None) -> Any:
    """The scanner's coils at the pixel centres, as ``Scan.coil_maps`` holds them."""
    import torch

    from spectramr_io.scanner_entries import _pixels
    from spectramr_io.scanner_twin import _given_coils, _seed

    if (given := _given_coils(scanner, maps.pd)) is not None:
        return _pixels(given, os)
    host = _native.scanner_coil_maps(
        matrix, tuple(maps.pd.shape), int(scanner.n_coils),
        _seed("coil_seed", scanner.coil_seed), False, threads,
    )  # fmt: skip
    return torch.from_numpy(host).to(maps.pd.device)


def scan_slice(
    seq: PulseqSequence,
    maps: Any,
    scanner: Any,
    *,
    noise_seed: int | None,
    threads: int | None,
) -> Any:
    """``scan`` of one slice with a slice profile, an ``r2_prime``, a drift or scaled gradients: the signal of the bins through the slice, summed
    before the transform. Returns a ``Scan`` whose method is ``closed``."""
    import numpy as np
    import torch

    from spectramr_io.scanner_twin import Scan, _convert
    from spectramr_io.scanner_volume import _coils, _noise_std

    errors = scanner.errors or scanner_errors.ScannerErrors()
    drifting = set(errors.beyond_scan()) <= {"slice_profile", "field_drift"}
    if _per_line(scanner) and (scanner.concomitant or not drifting):
        raise refuse("gradient errors, motion and concomitant fields of a slice are not in it")
    scanner = for_lines(scanner)
    events = seq.timeline()
    nx = len(events[0].k) if events else 0
    h, w = maps.pd.shape
    if not nx or w % nx or h % (w // nx):
        raise ValueError(f"closed form: the object grid {h} x {w} does not match {nx} samples")
    os = w // nx
    ny = h // os
    flat = errors.slice_profile == "uniform"
    width = float(maps.slice_mm) * (1.0 if flat else errors.slice_extent)
    bins = 1 if flat else errors.slice_bins
    dz = width / bins
    rel = (np.arange(bins) + 0.5) * dz - 0.5 * width
    scales = None if flat else scanner_errors.profile_scales(seq, errors.slice_profile, rel)
    coils = _coils(scanner, maps, (1, h, w), (ny, nx), threads)
    # A spin echo of a uniform slice as ``scan`` without r2_prime has it: without what survives the
    # repetition, and the phases of the pulses and the receiver left out.
    echo = flat and any(back for _, back in _native.sequence_pulse_roles(seq.native))
    kspace, a, std, _ = _run(
        seq, [maps] * bins, scanner, matrix=(ny, nx), z_mm=[float(v) for v in rel], layer_mm=dz, voxel_mm=float(maps.slice_mm),
        weight=dz / float(maps.slice_mm), scales=scales,
        coils=coils.expand(-1, bins, -1, -1),
        noise=tuple(_noise_std(seq, maps, scanner, (ny, nx), float(maps.slice_mm))),
        noise_seed=None if echo else noise_seed, t2_prime_ms=t2_prime_of(maps, None), threads=threads,
        ideal_spoiling=echo,
    )  # fmt: skip
    if echo:
        turn = torch.as_tensor(a["phase"], device=kspace.device)
        kspace = kspace * torch.polar(torch.ones_like(turn), -turn).to(kspace.dtype)[:, None]
        if noise_seed is not None:
            kspace = noisy(kspace.flatten(1), std, noise_seed, threads).reshape(kspace.shape)
    rows = np.rint(a["ky"] / seq.gradient_gain[1] * float(maps.fov_mm[0]) * 1e-3).astype(np.int64) + ny // 2
    pixel = _pixels_of(scanner, maps, (ny, nx), os, threads)
    event = a["events"][a["reference"]]
    out = Scan(
        kspace=kspace,
        line_index=torch.from_numpy(rows).to(maps.pd.device),
        coil_maps=pixel,
        te_ms=float(event.sample_times_s[nx // 2] - event.t_excitation_s) * 1e3,
        tr_ms=a["tr"] * 1e3,
        b_value=a["b"],
        b_tensor=np.asarray(a["b_tensor"]),
        noise_std=std,
        method="closed",
    )
    return _convert(out, scanner)
