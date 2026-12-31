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
``B : D`` with the b-tensor of each line. Perfusion, magnetisation transfer, exchange and motion within a readout are
``play(physics=)``'s (``spin_physics``). Flowing blood (``maps.flow``, ``blood_flow``) is added to
both ``scan`` and ``play`` by running the blood alone a second time.

``play`` takes any sequence instead of that spin echo, from an extended phase graph: every pulse,
gradient and readout of the file in its order, with T2' and concomitant fields if asked for.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial, wraps
from typing import Any

from spectramr_io import _native, dispatch
from spectramr_io._kept import Kept
from spectramr_io.contrast_signal import require_contrast
from spectramr_io.digitiser import Digitised, Digitiser, digitise
from spectramr_io.echo_error import EchoError
from spectramr_io.fat_pulse import with_fat_pulse
from spectramr_io.full_pulses import FullPulses, refuse_beside
from spectramr_io.gradient_gain import with_gradient_scale
from spectramr_io.interference import Interference
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.receive_band import ReceiveBand
from spectramr_io.reception import coil_matrix, coupled, with_reception
from spectramr_io.reception import refuse as refuse_reception
from spectramr_io.scanner_errors import ScannerErrors, as_played
from spectramr_io.tissue_maps import Slab, refuse_tensor, t2_prime_of, total_ppm, whole_thickness

__all__ = ["Played", "Scan", "ScannerCondition", "object_coils", "play", "scan"]

#: The op's row in ``coverage.TENSOR_OPS``.
SCAN = "scanner_twin:scan"
PLAY = "scanner_twin:play"
_RECEIVED = {"receive_band": ReceiveBand, "interference": Interference, "echo": EchoError}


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

    ``noise_covariance`` and ``coil_coupling`` are square, one row a coil (``reception``); None is
    independent noise of equal size and coils that do not see each other. ``snr_exponent`` lets
    the SNR go as ``B^snr_exponent`` above 3 T, where ``noise_crossover_t`` alone gives about ``B``.

    ``receive_band`` (:class:`~spectramr_io.receive_band.ReceiveBand`) colours the noise, ``interference``
    (:class:`~spectramr_io.interference.Interference`) adds tones and spikes, and ``echo``
    (:class:`~spectramr_io.echo_error.EchoError`) shifts the echo and turns its phase. None leaves each out.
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
    noise_covariance: Any = None
    coil_coupling: Any = None
    snr_exponent: float | None = None
    receive_band: ReceiveBand | None = None
    interference: Interference | None = None
    echo: EchoError | None = None

    def __post_init__(self) -> None:
        for name, kind in _RECEIVED.items():
            v = getattr(self, name)
            if v is not None and not isinstance(v, kind):
                raise TypeError(f"{name} must be a {kind.__name__} or None, got {v!r}")
        for name in ("noise_covariance", "coil_coupling"):
            object.__setattr__(self, name, coil_matrix(name, getattr(self, name)))
        p = self.snr_exponent
        if p is not None and (isinstance(p, bool) or not 1.0 <= p <= 2.0):
            raise ValueError(f"snr_exponent must be in [1, 2] or None, got {p!r}")

    def _steeper(self, field_t: float) -> float:
        """The SNR at ``field_t`` with ``snr_exponent`` over that without."""
        if self.snr_exponent is None or field_t <= 3.0:
            return 1.0
        gain = _native.scanner_snr_gain(float(field_t), float(self.noise_crossover_t))
        return (float(field_t) / 3.0) ** self.snr_exponent / gain

    @property
    def snr0_at_3t(self) -> float:
        """``snr0`` on the scale the kernels take. Every scan reads it, so it refuses what the scan
        at hand would leave out."""
        refuse_reception(self)
        if self.errors is not None:
            self.errors.refuse_line_terms()
        out = float(self.snr0)
        if self.snr0_field_t != 3.0:
            if not (math.isfinite(self.snr0_field_t) and self.snr0_field_t > 0):
                raise ValueError(f"snr0_field_t must be positive, got {self.snr0_field_t}")
            crossover = float(self.noise_crossover_t)
            out /= _native.scanner_snr_gain(float(self.snr0_field_t), crossover)
        if self.snr_exponent is None:
            return out
        return out * self._steeper(float(self.field_t)) / self._steeper(float(self.snr0_field_t))


@dataclass(frozen=True)
class Scan:
    """``kspace`` ``(coil, n_lines, nx)`` complex64, ``line_index`` ``(n_lines,)`` int64,
    ``coil_maps`` ``(coil, ny, nx)`` complex64, all on the maps' device. ``b_value`` (s/mm^2),
    ``b_tensor`` and ``tr_ms`` are those of the line nearest ky = 0. ``coil_maps`` have the coupling
    of the coils in them and ``reception`` holds its matrices; ``noise_std`` is that before both."""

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
    reception: dict[str, Any] | None = None
    gradient_gain: tuple[float, float, float] | None = None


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


#: The seeded coils of the last scans: the contrasts of a session have the same.
_COILS = Kept(4)


def seeded_coils(
    scanner: ScannerCondition, pd: Any, matrix: tuple[int, int], on_cells: bool, threads: int | None
) -> Any:
    """The coils of ``coil_seed``, or uniform ones without a seed, on the cells of the object ``pd`` or at the pixels of ``matrix``."""
    import torch

    seed = _seed("coil_seed", scanner.coil_seed)
    key = tuple(matrix), tuple(pd.shape), int(scanner.n_coils), seed, on_cells, threads
    host = _COILS.of(None, key, lambda: _native.scanner_coil_maps(*key))
    # A copy: the caller may write into its maps.
    return torch.from_numpy(host).to(pd.device, copy=True)


def object_coils(
    scanner: ScannerCondition, maps: Any, matrix: tuple[int, int], threads: int | None = None
) -> Any:
    """The coils of ``scanner`` on the object grid of ``maps``. Those of ``coil_seed`` are placed for
    an image of ``matrix``: to scan one patient at two matrices, draw them here once and pass them
    as ``coil_maps``, or they move by half the difference of the voxels. The maps have the
    ``coil_coupling`` of ``scanner`` in them, as its samples do."""
    given = _given_coils(scanner, maps.pd)
    if given is not None:
        return coupled(scanner, given)
    seed, ny, nx = _seed("coil_seed", scanner.coil_seed), int(matrix[0]), int(matrix[1])
    h, w = maps.pd.shape
    if seed is not None and (min(ny, nx) < 1 or h % ny or w % nx or h // ny != w // nx):
        raise ValueError(
            f"object_coils: the object grid {h} x {w} is not the matrix {ny} x {nx} times one whole "
            "oversampling, so the seeded coils have no place on it; render the maps for that matrix"
        )
    return coupled(scanner, seeded_coils(scanner, maps.pd, (ny, nx), True, threads))


@with_gradient_scale
@with_reception("kspace")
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
    beyond = set() if scanner.errors is None else set(scanner.errors.beyond_scan())
    closed = beyond <= {"slice_profile", "field_drift"}
    asked = beyond or getattr(maps, "r2_prime", None) is not None or seq.gradient_gain != (1.0,) * 3
    if closed and asked:
        if method != "auto":
            raise ValueError(
                "scan: with a slice profile, field_drift, gradient_scale_error or r2_prime method must be "
                f"'auto', got {method!r}"
            )
        from spectramr_io.scanner_closed_slice import scan_slice

        return scan_slice(seq, maps, scanner, noise_seed=noise_seed, threads=threads)
    if scanner.errors is not None:
        scanner.errors.refuse_line_terms()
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


def _convert(out: Any, scanner: ScannerCondition, coil_level: Any = None) -> Any:
    """``out`` with its samples through the scanner's converter, if it has one. ``coil_level`` is the
    noise of each coil over that of ``out``."""
    refuse_reception(scanner)
    if scanner.digitiser is None:
        return out
    name = "kspace" if isinstance(out, Scan) else "signal"
    level = _sample_noise(out)
    if coil_level is not None:
        level = level * coil_level.reshape(-1, *(1,) * (getattr(out, name).ndim - 1))
    samples, info = digitise(getattr(out, name), scanner.digitiser, level)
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
    reception: dict[str, Any] | None = None
    gradient_gain: tuple[float, float, float] | None = None


def _with_slab(run: Callable[..., Played]) -> Callable[..., Played]:
    """A play that adds the layers of a ``Slab``, with the noise and the converter of one."""

    @wraps(run)
    def played(seq: PulseqSequence, maps: Any, scanner: ScannerCondition, **kw: Any) -> Played:
        if not isinstance(maps, Slab):
            return run(seq, maps, scanner, **kw)
        whole_thickness(maps, "play")
        exact = replace(scanner, digitiser=None)
        if scanner.coil_maps is None and scanner.coil_seed is not None:
            ny, nx = (int(n) for n in kw["matrix"])
            coils = object_coils(scanner, maps.layers[0], (ny, nx), kw.get("threads"))
            exact = replace(exact, coil_maps=coils, coil_seed=None)
        share, seed = 1.0 / len(maps.layers), kw.pop("noise_seed")
        plays = [
            run(seq, replace(m, pd=m.pd * share), exact, noise_seed=None if i else seed, **kw)
            for i, m in enumerate(maps.layers)
        ]

        def worst(name: str) -> Any:
            return max((v for p in plays if (v := getattr(p, name)) is not None), default=None)

        most = {name: worst(name) for name in ("states", "dropped", "merged", "fit_error")}
        return _convert(replace(plays[0], signal=sum(p.signal for p in plays), **most), scanner)

    return played


@with_gradient_scale
@with_reception("signal")
@_with_slab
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
    physics: Any = None,
) -> Played:
    """Play any ``seq`` through ``maps`` on ``scanner``, for an image of ``matrix``. The layers of a ``Slab`` are played one by
    one and averaged; ``states``, ``dropped``, ``merged`` and ``fit_error`` are then those of the worst.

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

    ``physics``, a ``spin_physics.SpinPhysics``, adds pools that exchange, diffusion tensors, labelled blood, motion
    while the sequence plays and blood with its history of pulses (``spin_play``).
    """
    if not isinstance(seq, PulseqSequence):
        raise TypeError(f"seq must be a PulseqSequence, got {type(seq).__name__}")
    require_contrast(maps, seq)
    t2_prime_ms = t2_prime_of(maps, t2_prime_ms)
    if physics is None and getattr(maps, "diffusion", None) is not None:
        from spectramr_io.spin_compartments import tensor_physics

        physics = tensor_physics([maps])
    if physics is not None:
        from spectramr_io.spin_play import refuse, spin_slice

        if refuse(physics, scanner, method, pulses, [maps]).active():
            return spin_slice(
                seq, maps, scanner, physics, matrix=(int(matrix[0]), int(matrix[1])), noise_seed=noise_seed,
                t2_prime_ms=t2_prime_ms, offset_mm=float(offset_mm), min_amplitude=float(min_amplitude),
                readouts=readouts, threads=threads, pulses=pulses,
            )  # fmt: skip
    if pulses is not None:
        refuse_beside(scanner, method, getattr(maps, "flow", None))
    if getattr(maps, "flow", None) is not None:
        from spectramr_io.blood_flow import flowing

        run = partial(
            play, matrix=matrix, t2_prime_ms=t2_prime_ms, offset_mm=offset_mm,
            min_amplitude=min_amplitude, readouts=readouts, method=method, threads=threads,
        )  # fmt: skip
        return flowing(run, seq, maps, scanner, noise_seed, "signal")
    if (
        pulses is not None
        or method != "cells"
        or (scanner.errors is not None and scanner.errors.active())
    ):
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
