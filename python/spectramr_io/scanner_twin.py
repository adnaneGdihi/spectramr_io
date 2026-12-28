"""The scanner twin: a played spin-echo sequence through tissue maps, on the maps' device.

``scan`` takes any object with the fields of ``TissueMaps`` (``t1_ms``, ``t2_ms``, ``pd``,
``adc``, ``ppm`` float32 ``(ny * os, nx * os)`` tensors, ``adc_known``, ``field_t``, ``fov_mm``,
``slice_mm``). The result is SIMULATED data and supports no statement about a real scanner.

``S_l = PD |Mz_l sin a| sin^2(r/2) exp(-TE/T2) exp(-b_l ADC)`` with flip angles scaled by B1;
k-space is ``(coil, line, nx)`` centred, sign ``exp(-2 pi i k.r)``. Noise per coil, sample and
component has standard deviation ``1 / (snr0 g V sqrt(T_acq))``. ``snr0`` is an assumption and ``g``
the SNR over that at 3 T, as ``B^(7/4)`` below ``noise_crossover_t`` (coil noise) and ``B`` above.
Not in the closed form: slice profile, motion, T2*, eddy currents, gradient delay, concomitant
fields; ``play`` has them. ``maps.diffusion`` replaces ``b ADC`` by
``B : D`` with the b-tensor of each line. Not modelled: perfusion, flow, coil coupling;
magnetisation transfer and exchange are ``saturation_scan``'s. Flowing blood (``maps.flow``, ``blood_flow``) is added to
both ``scan`` and ``play`` by running the blood alone a second time.

``play`` takes any sequence instead of that spin echo, from an extended phase graph: every pulse,
gradient and readout of the file in its order, with T2' and concomitant fields if asked for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

from spectramr_io import _native, dispatch
from spectramr_io.contrast_signal import require_contrast
from spectramr_io.digitiser import Digitised, Digitiser, digitise
from spectramr_io.fat_pulse import with_fat_pulse
from spectramr_io.full_pulses import FullPulses, refuse_beside
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.scanner_errors import ScannerErrors, as_played
from spectramr_io.tissue_maps import Slab, refuse_tensor, t2_prime_of, total_ppm, whole_thickness

__all__ = ["Played", "Scan", "ScannerCondition", "object_coils", "play", "scan"]

#: The op's row in ``coverage.TENSOR_OPS``.
SCAN = "scanner_twin:scan"
PLAY = "scanner_twin:play"


@dataclass(frozen=True)
class ScannerCondition:
    """One scanner. ``b0_hz`` (off-resonance) and ``b1_scale`` (B1+ over nominal) are scalars or
    tensors on the object grid. The receive field B1- is ``coil_maps``, complex64
    ``(n_coils, h, w)`` on that grid, or else drawn from ``coil_seed`` (``None``: uniform).

    ``b0_axis`` is the direction of the static field, across the bore in a Halbach magnet.
    ``concomitant`` adds the exact concomitant fields of the gradients, which only ``play`` does.
    ``digitiser`` converts the samples after the noise; ``None`` keeps them exact.
    ``snr0`` is the SNR of unit signal for 1 mm^3 and 1 s at ``snr0_field_t``, so that a value measured
    on a low-field scanner is used as it is and not scaled down from 3 T.
    ``errors`` are the imperfections of ``scanner_errors``, unknown to the reconstruction.

    ``b0_spread_hz`` float32 ``(3, h, w)``, or ``(3, L, h, w)`` for layers, is how far the
    off-resonance changes across a voxel along x, y and z (``patient_susceptibility.
    intravoxel_spread``). A sample at net dephasing time ``tau`` keeps the share
    ``prod sinc(spread tau)``: T2* loss, none at the centre of a spin echo.
    """

    field_t: float
    n_coils: int = 4
    coil_seed: int | None = field(kw_only=True)
    b0_hz: Any = 0.0
    b1_scale: Any = 1.0
    snr0: float = 12.0
    noise_crossover_t: float = 0.5
    coil_maps: Any = None
    b0_axis: str = "z"
    concomitant: bool = False
    digitiser: Digitiser | None = None
    errors: ScannerErrors | None = None
    snr0_field_t: float = 3.0
    b0_spread_hz: Any = None

    @property
    def snr0_at_3t(self) -> float:
        """``snr0`` on the scale the kernels take."""
        if self.snr0_field_t == 3.0:
            return float(self.snr0)
        if not (math.isfinite(self.snr0_field_t) and self.snr0_field_t > 0):
            raise ValueError(f"snr0_field_t must be positive, got {self.snr0_field_t}")
        crossover = float(self.noise_crossover_t)
        return float(self.snr0) / _native.scanner_snr_gain(float(self.snr0_field_t), crossover)


@dataclass(frozen=True)
class Scan:
    """``kspace`` ``(coil, n_lines, nx)`` complex64, ``line_index`` ``(n_lines,)`` int64,
    ``coil_maps`` ``(coil, ny, nx)`` complex64, all on the maps' device. ``b_value`` (s/mm^2),
    ``b_tensor`` and ``tr_ms`` are those of the line nearest ky = 0."""

    kspace: Any
    line_index: Any
    coil_maps: Any
    te_ms: float
    tr_ms: float
    b_value: float
    b_tensor: Any
    noise_std: float
    method: str
    digitised: Digitised | None = None
    simulated: bool = True


def _seed(name: str, v: int | None) -> int | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < 2**64:
        raise ValueError(f"{name} must be an int in [0, 2**64) or None, got {v!r}")
    return v


def _map(name: str, t: Any, shape: Any) -> Any:
    import torch

    if not isinstance(t, torch.Tensor):
        raise TypeError(f"scan: {name} must be a tensor, got {type(t).__name__}")
    if t.dtype != torch.float32 or t.ndim != 2 or (shape is not None and t.shape != shape):
        raise ValueError(
            f"scan: {name} must be float32 {tuple(shape) if shape else '(y, x)'}, "
            f"got {t.dtype} {tuple(t.shape)}"
        )
    return t


def _object(maps: Any, scanner: ScannerCondition, tensor: bool = False) -> list[Any]:
    """The seven maps both ops read, checked. Only an op with ``tensor`` takes a diffusion tensor."""
    import torch

    if not tensor:
        refuse_tensor(maps, "play")
    if float(scanner.field_t) != float(maps.field_t):
        raise ValueError(
            f"scan: scanner.field_t {scanner.field_t} differs from maps.field_t {maps.field_t}"
        )
    if scanner.b0_axis not in ("x", "y", "z"):
        raise ValueError(f"b0_axis must be 'x', 'y' or 'z', got {scanner.b0_axis!r}")
    pd = _map("pd", maps.pd, None)
    shape = pd.shape
    tensors = [_map(n, getattr(maps, n), shape) for n in ("t1_ms", "t2_ms")] + [pd]
    tensors += [_map("adc", maps.adc, shape), _map("ppm", total_ppm(maps), shape)]
    for name, value in (("b0_hz", scanner.b0_hz), ("b1_scale", scanner.b1_scale)):
        if isinstance(value, torch.Tensor):
            tensors.append(_map(name, value, shape))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            tensors.append(torch.full(shape, float(value), dtype=torch.float32, device=pd.device))
        else:
            raise TypeError(f"scan: {name} must be a number or a tensor, got {value!r}")
    return tensors


def _tensor(maps: Any) -> Any:
    """``maps.diffusion`` checked against the grid of ``pd``, or None."""
    import torch

    d = getattr(maps, "diffusion", None)
    if d is None:
        return None
    if not maps.adc_known:
        raise ValueError("scan: maps with a diffusion tensor and adc_known false")
    want = (6, *maps.pd.shape)
    if not isinstance(d, torch.Tensor) or d.dtype != torch.float32 or tuple(d.shape) != want:
        raise ValueError(f"scan: maps.diffusion must be a float32 tensor of shape {want}")
    if d.device != maps.pd.device:
        raise ValueError(f"scan: maps.diffusion is on {d.device}, the maps on {maps.pd.device}")
    return d.contiguous()


def _spread(scanner: ScannerCondition, pd: Any, layers: int | None = None) -> Any:
    """``scanner.b0_spread_hz`` checked against the grid of ``pd``, or None."""
    import torch

    s = scanner.b0_spread_hz
    if s is None:
        return None
    shapes = [(3, *pd.shape)] + ([(3, layers, *pd.shape)] if layers else [])
    if not isinstance(s, torch.Tensor) or s.dtype != torch.float32 or tuple(s.shape) not in shapes:
        raise ValueError(f"b0_spread_hz must be a float32 tensor of shape {shapes}")
    if s.device != pd.device:
        raise ValueError(f"b0_spread_hz is on {s.device}, the maps on {pd.device}")
    return s.contiguous()


def _given_coils(scanner: ScannerCondition, pd: Any) -> Any:
    """The scanner's own coil maps on the object grid, or None."""
    import torch

    c = scanner.coil_maps
    if c is None:
        return None
    if scanner.coil_seed is not None:
        raise ValueError("give coil_maps or coil_seed, not both")
    want = (int(scanner.n_coils), *pd.shape)
    if not isinstance(c, torch.Tensor) or c.dtype != torch.complex64 or tuple(c.shape) != want:
        raise ValueError(f"scan: coil_maps must be a complex64 tensor of shape {want}")
    if c.device != pd.device:
        raise ValueError(f"scan: coil_maps are on {c.device}, the maps on {pd.device}")
    if not bool(torch.isfinite(torch.view_as_real(c)).all()):
        raise ValueError("scan: coil_maps hold a non-finite value")
    return c


def object_coils(
    scanner: ScannerCondition, maps: Any, matrix: tuple[int, int], threads: int | None = None
) -> Any:
    """The coils of ``scanner`` on the object grid of ``maps``. Those of ``coil_seed`` are placed for
    an image of ``matrix``: to scan one patient at two matrices, draw them here once and pass them
    as ``coil_maps``, or they move by half the difference of the voxels."""
    import torch

    given = _given_coils(scanner, maps.pd)
    if given is not None:
        return given
    seed, ny, nx = _seed("coil_seed", scanner.coil_seed), int(matrix[0]), int(matrix[1])
    host = _native.scanner_coil_maps(
        (ny, nx), tuple(maps.pd.shape), int(scanner.n_coils), seed, True, threads
    )
    return torch.from_numpy(host).to(maps.pd.device)


@with_fat_pulse("kspace")
def scan(
    seq: PulseqSequence,
    maps: Any,
    scanner: ScannerCondition,
    *,
    noise_seed: int | None,
    method: str = "auto",
    threads: int | None = None,
) -> Scan:
    """Scan ``maps`` with ``seq`` on ``scanner``. ``noise_seed=None`` adds no noise. The maps'
    device picks the backend; nothing is copied to the host for a CUDA scan. A ``Slab`` is scanned
    layer by layer and the signals averaged, with the noise of one acquisition of its ``slice_mm``. With a slice profile
    in ``scanner.errors`` the scan is ``scanner_closed``'s: ``method`` must be ``auto``, and
    spoiled gradient echoes are served too."""
    if not isinstance(seq, PulseqSequence):
        raise TypeError(f"seq must be a PulseqSequence, got {type(seq).__name__}")
    require_contrast(maps, seq)
    if scanner.concomitant:
        raise ValueError("scan: the closed form has no concomitant fields; use play()")
    if getattr(maps, "flow", None) is not None and not isinstance(maps, Slab):
        from spectramr_io.blood_flow import flowing

        run = partial(scan, method=method, threads=threads)
        return flowing(run, seq, maps, scanner, noise_seed, "kspace")
    if isinstance(maps, Slab):
        out = _scan_slab(seq, maps, scanner, noise_seed, method=method, threads=threads)
        return _convert(out, scanner)
    beyond = [] if scanner.errors is None else scanner.errors.beyond_scan()
    if beyond == ["slice_profile"] or (not beyond and getattr(maps, "r2_prime", None) is not None):
        if method != "auto":
            raise ValueError(
                f"scan: with a slice profile or r2_prime method must be 'auto', got {method!r}"
            )
        from spectramr_io.scanner_closed_slice import scan_slice

        return scan_slice(seq, maps, scanner, noise_seed=noise_seed, threads=threads)
    if scanner.errors is not None:
        if names := scanner.errors.beyond_scan():
            raise ValueError(f"scan: the closed form has no {', '.join(names)}; use play()")
        maps = as_played(maps, scanner.errors.fat_suppression)
    tensors = _object(maps, scanner, tensor=True)
    fov = (float(maps.fov_mm[0]), float(maps.fov_mm[1]))
    out = dispatch.op(
        SCAN,
        *tensors,
        native_seq=seq.native,
        fov_mm=fov,
        slice_mm=float(maps.slice_mm),
        field_t=float(maps.field_t),
        adc_known=bool(maps.adc_known),
        snr0=scanner.snr0_at_3t,
        noise_crossover_t=float(scanner.noise_crossover_t),
        n_coils=int(scanner.n_coils),
        coil_seed=_seed("coil_seed", scanner.coil_seed),
        coils=_given_coils(scanner, tensors[2]),
        noise_seed=_seed("noise_seed", noise_seed),
        method=method,
        threads=threads,
        spread=_spread(scanner, tensors[2]),
        tensor=_tensor(maps),
    )
    return _convert(Scan(**out), scanner)


def _scan_slab(
    seq: PulseqSequence, maps: Slab, scanner: ScannerCondition, noise_seed: int | None, **kw: Any
) -> Scan:
    whole_thickness(maps, "scan")
    exact = replace(scanner, digitiser=None)
    scans = [scan(seq, layer, exact, noise_seed=None, **kw) for layer in maps.layers]
    total = sum(s.kspace for s in scans) / len(scans)
    if noise_seed is not None:
        empty = replace(maps.layers[0], pd=maps.pd.new_zeros(maps.pd.shape), flow=None)
        total = total + scan(seq, empty, exact, noise_seed=noise_seed, **kw).kspace
    return replace(scans[0], kspace=total)


def _convert(out: Any, scanner: ScannerCondition) -> Any:
    """``out`` with its samples through the scanner's converter, if it has one."""
    if scanner.digitiser is None:
        return out
    name = "kspace" if isinstance(out, Scan) else "signal"
    samples, info = digitise(getattr(out, name), scanner.digitiser, _sample_noise(out))
    return replace(out, **{name: samples}, digitised=info)


def _sample_noise(out: Any) -> Any:
    """The noise level of each sample: one number for a scan, one per readout for a play."""
    if isinstance(out, Scan):
        return out.noise_std
    import numpy as np

    return np.repeat(np.asarray(out.noise_std, dtype=np.float64), out.samples)


@dataclass(frozen=True)
class Played:
    """The samples of every readout in play order. ``signal`` is ``(coil, sample)`` complex64 on
    the maps' device. ``k`` ``(sample, 3)`` in cycles/m and ``t_s`` ``(sample,)`` count from the
    last RF pulse, ``samples`` is the length of each readout and ``noise_std`` its noise level.
    ``states`` is the size of the phase graph and ``dropped`` the largest amplitude left out. For
    ``method="cells"`` with a rotation, ``states`` counts the ways through the poses that are kept
    apart, at the excitation that has the most, and only of coherences that some readout sees: it can
    be below the count of the object at rest. ``k`` stays the sequence's under gradient errors and
    ``k_played`` is what the scanner did. ``merged`` is the largest amplitude (of the equilibrium)
    that errors set apart and that is played in one place, times what that puts wrong (radians, for
    ``"tissues"``); None for ``"cells"`` without a rotation. Many add up in a sample.
    ``fit_error``, of ``"tissues"``, is the error of the fit alone: what the few images that stand for
    the cells may put a checked sample off, over the largest of the play, so it says little about a
    readout much weaker than that. It is no bound on the play: ``merged``, the states below
    ``min_amplitude``, the samples not checked and the model itself are not in it."""

    signal: Any
    k: Any
    t_s: Any
    samples: list[int]
    noise_std: Any
    states: int
    dropped: float
    digitised: Digitised | None = None
    simulated: bool = True
    k_played: Any = None
    merged: float | None = None
    fit_error: float | None = None


@with_fat_pulse("signal")
def play(
    seq: PulseqSequence,
    maps: Any,
    scanner: ScannerCondition,
    *,
    matrix: tuple[int, int],
    noise_seed: int | None,
    t2_prime_ms: Any = None,
    offset_mm: float = 0.0,
    min_amplitude: float = 1e-4,
    readouts: list[bool] | None = None,
    method: str = "cells",
    threads: int | None = None,
    pulses: FullPulses | None = None,
) -> Played:
    """Play any ``seq`` through ``maps`` on ``scanner``, for an image of ``matrix``.

    The signal is referred to the receiver phase: an excitation and an ADC of equal phase give a
    real positive free induction decay. ``t2_prime_ms`` (a map) adds reversible dephasing, in place of
    that of ``maps.r2_prime``.
    ``offset_mm`` is the slice position along z, which matters with concomitant fields. Coherences
    that stay below ``min_amplitude`` of the equilibrium magnetisation are left out. ``readouts``, one
    bool per readout, names those to sample; the noise-free samples of the others are 0.

    ``method="cells"`` follows the states in every cell. ``"tissues"`` follows them once per distinct
    tissue and sums the cells by a non-uniform transform (``scanner_tissue``): far cheaper for a
    patient of a few tissues, equal up to the errors stated there, and refused where it does not serve.

    ``pulses`` plays the RF pulses from their samples (``full_pulses``) and serves frequency offsets, which the hard
    pulses of the default refuse. ``maps`` then lie at ``offset_mm``, which is where an off-centre slice is.
    """
    if not isinstance(seq, PulseqSequence):
        raise TypeError(f"seq must be a PulseqSequence, got {type(seq).__name__}")
    if isinstance(maps, Slab):
        raise ValueError("play: a Slab is served by scan() or play_volume()")
    require_contrast(maps, seq)
    t2_prime_ms = t2_prime_of(maps, t2_prime_ms)
    if pulses is not None:
        refuse_beside(scanner, method, getattr(maps, "flow", None))
    if getattr(maps, "flow", None) is not None:
        from spectramr_io.blood_flow import flowing

        run = partial(
            play, matrix=matrix, t2_prime_ms=t2_prime_ms, offset_mm=offset_mm,
            min_amplitude=min_amplitude, readouts=readouts, method=method, threads=threads,
        )  # fmt: skip
        return flowing(run, seq, maps, scanner, noise_seed, "signal")
    if pulses is not None or method != "cells" or (scanner.errors is not None and scanner.errors.active()):
        from spectramr_io.scanner_volume import play_slice

        return play_slice(
            seq, maps, scanner, matrix=(int(matrix[0]), int(matrix[1])), noise_seed=noise_seed,
            t2_prime_ms=t2_prime_ms, offset_mm=float(offset_mm),
            min_amplitude=float(min_amplitude), readouts=readouts, threads=threads, method=method,
            pulses=pulses,
        )  # fmt: skip
    tensors = _object(maps, scanner)
    pd = tensors[2]
    if t2_prime_ms is not None:
        t2_prime_ms = _map("t2_prime_ms", t2_prime_ms, pd.shape)
    ny, nx = (int(n) for n in matrix)
    coils = object_coils(scanner, maps, (ny, nx), threads)
    out = dispatch.op(
        PLAY,
        *tensors,
        coils=coils,
        t2_prime=t2_prime_ms,
        native_seq=seq.native,
        adc_known=bool(maps.adc_known),
        matrix=(ny, nx),
        fov_mm=(float(maps.fov_mm[0]), float(maps.fov_mm[1])),
        slice_mm=float(maps.slice_mm),
        field_t=float(maps.field_t),
        offset_mm=float(offset_mm),
        concomitant=scanner.b0_axis if scanner.concomitant else None,
        min_amplitude=float(min_amplitude),
        snr0=scanner.snr0_at_3t,
        noise_crossover_t=float(scanner.noise_crossover_t),
        noise_seed=_seed("noise_seed", noise_seed),
        readouts=readouts,
        threads=threads,
        spread=_spread(scanner, pd),
    )
    return _convert(Played(**out), scanner)
