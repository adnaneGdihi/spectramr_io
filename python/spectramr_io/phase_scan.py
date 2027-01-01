"""A gradient echo with several echoes, and the phase of its images apart by cause: simulated (:func:`acquire_phase`),
and found again from the k-space (:func:`separate_phase`). SIMULATED."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from spectramr_io._kept import Kept
from spectramr_io.field_separation import echo_frequency, separate_fields
from spectramr_io.image_grid import centred_image, voxel_mean
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.phase_budget import Coherence, coherence, concomitant_phase, refuse_unfollowed
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.scanner_fields import b0_harmonics, positions
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.sequence_encoding import Encoding, encoding_of, played_images
from spectramr_io.tissue_maps import total_ppm

__all__ = [
    "IN_PLANE",
    "PhaseParts",
    "PhaseScan",
    "acquire_phase",
    "measured_shift",
    "separate_phase",
]

#: The harmonics up to second order that differ from each other in the slice z = 0.
IN_PLANE = ("1", "x", "y", "xy", "x2-y2", "z2")
#: A pixel is analysed where its first image has this share of the brightest one.
_SEEN = 0.1
#: What ``_follow`` finds, which every scan of a protocol asks for.
_FOLLOWED = Kept(16)


@dataclass(frozen=True)
class PhaseParts:
    """Float32 on the image grid: ``tissue_phase`` and ``scanner_phase`` ``(echo, ny, nx)``, radians, not wrapped, which
    add up to the phase of the image after its coils are combined with their maps; the field of the object
    ``tissue_ppm`` and that of the scanner ``scanner_hz``, both ``(ny, nx)``."""

    tissue_phase: Any
    scanner_phase: Any
    tissue_ppm: Any
    scanner_hz: Any


@dataclass(frozen=True)
class PhaseScan:
    """``kspace`` ``(echo, coil, ny, nx)`` complex64, centred; ``tau_s`` the net dephasing time of each echo. ``truth`` holds
    means over the cells of a voxel with their density as weight, 0 where it is empty."""

    kspace: Any
    tau_s: tuple[float, ...]
    truth: PhaseParts
    noise_std: Any


def _parts(tau_s: Any, ppm: Any, hz: Any, field_t: float, more: Any = 0.0) -> PhaseParts:
    turn = -2.0 * math.pi * ppm.new_tensor(tau_s, dtype=ppm.dtype)[:, None, None]
    tissue, magnet = turn * GAMMA_MHZ_T * field_t * ppm, turn * hz + more
    return PhaseParts(*(v.float() for v in (tissue, magnet, ppm, hz)))


def _follow(seq: PulseqSequence, field_t: float) -> tuple[Encoding, list[Coherence]]:
    """The encoding of ``seq``, and the way of the coherence to the centre of k-space in each echo."""
    encoding = encoding_of(seq)
    if "ECO" not in encoding.labels:
        raise ValueError("acquire_phase: the sequence sets no label ECO")
    echo, off = encoding.labels["ECO"][encoding.readout], np.square(encoding.k).sum(1)
    ways = []
    for value in np.unique(echo):
        at = np.flatnonzero(echo == value)
        ways.append(coherence(seq, field_t, int(encoding.readout[at[off[at].argmin()]])))
    return encoding, ways


def acquire_phase(
    play: Callable[..., Any],
    seq: PulseqSequence,
    maps: Any,
    scanner: ScannerCondition,
    *,
    matrix: tuple[int, int],
    noise_seed: int | None,
    offset_mm: float = 0.0,
) -> PhaseScan:
    """``seq`` (``dixon``, or any Cartesian file whose label ``ECO`` counts the echoes) of ``maps`` on ``scanner``. ``play`` is
    ``scanner_twin.play`` or a call of it with options of its own."""
    import torch

    refuse_unfollowed(seq, maps, scanner)
    field_t = float(maps.field_t)
    encoding, ways = _FOLLOWED.of(seq, field_t, lambda: _follow(seq, field_t))
    out = play(seq, maps, scanner, matrix=matrix, noise_seed=noise_seed, offset_mm=offset_mm)
    images = played_images(out.signal, encoding, matrix, maps.fov_mm, "ECO")
    # No point is read twice, so this many samples fill every echo.
    if out.signal.shape[-1] != len(images) * matrix[0] * matrix[1]:
        raise ValueError(f"acquire_phase: an echo does not fill the matrix {tuple(matrix)}")

    weight = maps.pd.double()
    whole = voxel_mean(weight, maps.oversample)

    def seen(values: Any) -> Any:
        mean = voxel_mean(weight * values, maps.oversample) / whole
        return torch.where(whole > 0, mean, 0.0)

    more: Any = weight.new_tensor([w.pulses for w in ways])[:, None, None] * (whole > 0)
    if scanner.concomitant:
        shape = tuple(maps.pd.shape)
        where = 1e-3 * positions(
            shape, matrix, maps.fov_mm, offset_mm=offset_mm, device=weight.device
        )
        bent = [concomitant_phase(seq, w, where, field_t, scanner.b0_axis) for w in ways]
        more = more + seen(torch.stack(bent))
    hz = torch.as_tensor(scanner.b0_hz, dtype=torch.float64, device=weight.device)
    tau_s = tuple(w.tau_s for w in ways)
    return PhaseScan(
        kspace=torch.stack([kspace for kspace, _ in images.values()]),
        tau_s=tau_s,
        truth=_parts(tau_s, seen(total_ppm(maps).double()), seen(hz), field_t, more),
        noise_std=out.noise_std,
    )


@lru_cache(8)
def _in_plane(matrix: tuple[int, int], fov_mm: tuple[float, float], device: Any) -> Any:
    import torch

    where = positions(matrix, matrix, fov_mm, device=device)
    radius = 0.5 * min(fov_mm)
    return torch.stack([b0_harmonics(where, {name: 1.0}, radius_mm=radius) for name in IN_PLANE])


def measured_shift(images: Any, tau_s: Any, field_t: float) -> tuple[Any, Any]:
    """``(ppm, seen)`` ``(ny, nx)``: the whole field that the first two of ``images`` ``(echo, ny, nx)`` show, of object and scanner,
    0 where the first is dark, and the bool of where it is not. Wraps at half a turn between the two."""
    size = images[0].abs()
    seen = size > _SEEN * size.amax()
    return echo_frequency(images, tau_s) / (GAMMA_MHZ_T * field_t) * seen, seen


def separate_phase(
    kspace: Any, coils: Any, *, tau_s: Any, field_t: float, fov_mm: tuple[float, float]
) -> PhaseParts:
    """The :class:`PhaseParts` of ``kspace`` as in :class:`PhaseScan`, with ``coils`` ``(coil, ny, nx)`` known: the frequency between
    the first two echoes, whose part in the patterns ``IN_PLANE`` counts as the scanner's (``separate_fields`` says what
    that misses). 0 where the first image is dark."""
    image = (coils.conj() * centred_image(kspace)).sum(1)
    shift, mask = measured_shift(image, tau_s, field_t)
    # One over the variance of the difference of two phases, up to a factor.
    weight = 1.0 / image[:2].abs().square().clamp_min(1e-20).reciprocal().sum(0)
    basis = _in_plane(tuple(mask.shape), tuple(fov_mm), mask.device)
    hz = (GAMMA_MHZ_T * field_t * shift)[None]
    ppm, magnet = separate_fields(hz, weight[None], field_t=(field_t,), basis=basis, mask=mask)
    return _parts(tau_s, ppm, magnet[0] * mask, field_t)
