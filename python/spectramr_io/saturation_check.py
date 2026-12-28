"""Whether a saturation scan can be simulated, without solving or playing anything. SIMULATED data.

:func:`check_saturation` raises every refusal of ``acquire_mt`` and ``acquire_cest``, which call it.
Without ``maps`` it judges a configuration; what depends on the values of a patient is judged with them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from spectramr_io import _native
from spectramr_io.contrast_signal import FROZEN
from spectramr_io.fat_pulse import FatPulse
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.patient_twin import LESION_LABELS, PatientSpec
from spectramr_io.pool_spread import Spread
from spectramr_io.saturation_protocol import Readout, SaturationTrain
from spectramr_io.scanner_twin import ScannerCondition, _object, _seed
from spectramr_io.sequence_encoding import Encoding
from spectramr_io.tissue_maps import Slab
from spectramr_io.tissue_pools import (
    DEFAULT_SOLUTES,
    SOLUTES,
    TABLES,
    TissuePools,
    assumed,
    check_pools,
)

__all__ = ["check_poses", "check_saturation", "native_spec"]

#: MHz/T, as the sequence engine's.
_SERVED = {"gradient_delay_us", "eddy", "gradient_nonlinearity"}
#: What a caller may pass on to ``play``; the rest is set by the scan.
_OPTIONS = {"t2_prime_ms", "offset_mm", "min_amplitude", "method"}


def native_spec(
    field_t: float, solutes: Mapping[str, Any], lineshape: str, bound_t1_ms: float,
    train: SaturationTrain, images: Sequence[tuple[float, float]], tr_ms: float, flip_deg: float,
    steady: bool, fields: Sequence[int] | None = None,
) -> Any:  # fmt: skip
    """The checked description of the cycles that the kernel solves; ``fields`` is the row of B0 and
    B1+ of each image, None one for all."""
    steps = train.steps()
    return _native.SaturationSpec(
        field_t=float(field_t),
        solutes=[[ppm, s.t1_ms * 1e-3, s.t2_ms * 1e-3]
                 for s in solutes.values() for ppm in s.positions],
        bound_t1_s=bound_t1_ms * 1e-3, lineshape=lineshape, pulse=steps,
        step_s=train.pulse_ms * 1e-3 / len(steps), pulses=train.pulses, gap_s=train.gap_ms * 1e-3,
        delay_s=train.delay_ms * 1e-3, tr_s=float(tr_ms) * 1e-3, flip_deg=float(flip_deg),
        steady=bool(steady), images=[[float(o), float(a)] for o, a in images], fields=fields,
    )  # fmt: skip


def check_patient(maps: Any, pools: Any, scanner: ScannerCondition) -> None:
    """The refusals of ``maps`` and ``pools`` on ``scanner``, None where not known yet."""
    if maps is not None:
        if isinstance(maps, Slab):
            raise ValueError("saturation: a Slab is not served; scan its layers")
        if getattr(maps, "flow", None) is not None:
            raise ValueError("saturation: flowing blood is not served; leave out maps.flow")
        if FROZEN in getattr(maps, "record", {}):
            raise ValueError("saturation: maps of a frozen contrast hold no T1 to saturate")
        _object(maps, scanner)
    if pools is not None and not isinstance(pools, TissuePools):
        raise TypeError(f"pools must be TissuePools, got {type(pools).__name__}")
    if maps is not None and pools is not None:
        if float(pools.field_t) != float(maps.field_t):
            raise ValueError(f"the pools are of {pools.field_t} T, the maps of {maps.field_t} T")
        rows = (4 + 2 * len(pools.solutes), *maps.pd.shape)
        if tuple(pools.values.shape) != rows or pools.values.dtype != maps.pd.dtype:
            raise ValueError(
                f"pools.values must be float32 {rows}, got {tuple(pools.values.shape)}"
            )
    beyond = set() if scanner.errors is None else set(scanner.errors.beyond_scan())
    if "motion" in beyond:
        raise ValueError(
            "saturation: motion within an image is not served; give poses=, one pose per image"
        )
    if scanner.errors is not None and isinstance(scanner.errors.fat_suppression, FatPulse):
        raise ValueError("saturation: a FatPulse beside the train is not served; give a share")
    if names := sorted(beyond - _SERVED):
        raise ValueError(f"saturation: {', '.join(names)} of the scanner is not served")


def check_poses(poses: Any, images: int) -> Any:
    """``poses`` as float64 ``(images, 3)``: tx, ty (mm) and rz (degrees). None is rest."""
    import numpy as np

    if poses is None:
        return np.zeros((images, 3))
    out = np.array(poses, dtype=np.float64)
    if out.shape != (images, 3) or not np.isfinite(out).all():
        raise ValueError(
            f"saturation: poses must be finite (tx mm, ty mm, rz deg) of each of the {images} images, "
            f"got shape {out.shape}"
        )
    return out


def _check_kind(
    patient: PatientSpec,
    values: Mapping[str, Mapping[str, float]] | None,
    measured: Sequence[str],
    table: str,
) -> None:
    kinds = [patient.pathology, *(d.pathology for d in patient.also)]
    lesions = [n for k in kinds for n in LESION_LABELS.get(k, ())]
    if missing := [n for n in lesions if n not in TABLES[table] and n not in (values or {})]:
        raise ValueError(
            f"saturation: no exchange values are known for {missing}; give values= for them"
        )
    if guessed := {n: q for n in lesions if (q := assumed(n, measured, values, table))}:
        raise ValueError(f"saturation: not measured but assumed: {guessed}; give values= for them")


def check_saturation(
    *, train: SaturationTrain, readout: Readout, scanner: ScannerCondition,
    offset_hz: float | None = None, offsets_ppm: Sequence[float] | None = None,
    maps: Any = None, pools: TissuePools | None = None, field_t: float | None = None,
    fov_mm: tuple[float, float] | None = None, slice_mm: float | None = None,
    solutes: Sequence[str] = DEFAULT_SOLUTES, lineshape: str = "super_lorentzian",
    values: Mapping[str, Mapping[str, float]] | None = None, extrapolate: bool = False,
    pool_cv: Spread | None = None, pool_spatial_cv: Spread | None = None,
    pool_length_mm: float | None = None, measured: Sequence[str] = (),
    table: str = "standard",
    patient: PatientSpec | None = None, noise_seed: int | None = None, poses: Any = None,
    **options: Any,
) -> tuple[Encoding, list[tuple[float, float]]]:  # fmt: skip
    """Raise what ``acquire_mt`` (``offset_hz``) or ``acquire_cest`` (``offsets_ppm``) would refuse.

    With ``maps`` the field, field of view and slice are theirs, and without they must be given, as
    the time a readout takes depends on them. ``solutes``, ``lineshape``, ``values``,
    ``extrapolate`` and ``pool_cv``, ``pool_spatial_cv``, ``pool_length_mm``, ``measured``, ``table`` are
    those of ``tissue_pools`` and judged where ``pools`` is not given. ``patient`` is a kind of patient,
    whose lesions are held to ``measured``; its other tissues are with ``maps``.
    ``options`` are those of ``play``. Returns the encoded readout and the ``(offset ppm, b1 uT)`` of
    every image.
    """
    check_patient(maps, pools, scanner)
    if maps is not None:
        given = {"field_t": field_t, "fov_mm": fov_mm, "slice_mm": slice_mm}
        if twice := [n for n, v in given.items() if v is not None]:
            raise ValueError(f"check_saturation: {twice} are those of the maps")
        field_t, fov_mm, slice_mm = maps.field_t, maps.fov_mm, maps.slice_mm
        cells = tuple(int(n) * maps.oversample for n in readout.matrix)
        if tuple(maps.pd.shape) != cells:
            raise ValueError(
                f"matrix {tuple(readout.matrix)} does not fit maps of {tuple(maps.pd.shape)} cells"
            )
    if field_t is None or fov_mm is None or slice_mm is None:
        raise ValueError("check_saturation: needs maps, or field_t, fov_mm and slice_mm")
    if float(scanner.field_t) != float(field_t):
        raise ValueError(f"the scanner is of {scanner.field_t} T, the scan of {field_t} T")
    if wrong := sorted(set(options) - _OPTIONS):
        raise ValueError(f"saturation: unknown options {wrong}; known: {sorted(_OPTIONS)}")
    if options.get("method", "cells") not in ("cells", "tissues"):
        raise ValueError(f"unknown method {options['method']!r}; known: ['cells', 'tissues']")
    _seed("noise_seed", noise_seed)
    if pools is None:
        check_pools(
            field_t, solutes, lineshape, values, extrapolate, pool_cv, pool_spatial_cv,
            pool_length_mm, measured, table,
        )  # fmt: skip
        if patient is not None:
            _check_kind(patient, values, measured, table)
        lines, bound_t1_ms = {s: SOLUTES[s] for s in solutes}, 1000.0
    else:
        lines, lineshape, bound_t1_ms = pools.solutes, pools.lineshape, pools.bound_t1_ms
    images = _images(offset_hz, offsets_ppm, train, float(field_t))
    check_poses(poses, len(images))
    encoding = readout.encoding(fov_mm, float(slice_mm))
    events = encoding.sequence.timeline()
    idle = readout.tr_ms - 1e3 * max(float(e.sample_times_s[-1] - e.t_excitation_s) for e in events)
    if train.duration_ms + train.delay_ms > idle:
        raise ValueError(
            f"saturation: the train of {train.duration_ms:g} ms and its delay of {train.delay_ms:g} ms "
            f"do not fit in the {idle:.1f} ms that a TR of {readout.tr_ms:g} ms leaves after the readout"
        )
    native_spec(
        field_t, lines, lineshape, bound_t1_ms, train, images, readout.tr_ms, readout.flip_deg,
        readout.steady,
    )  # fmt: skip
    return encoding, images


def _images(
    offset_hz: float | None, offsets_ppm: Sequence[float] | None, train: SaturationTrain,
    field_t: float,
) -> list[tuple[float, float]]:  # fmt: skip
    if (offset_hz is None) == (offsets_ppm is None):
        raise ValueError("saturation: give either offset_hz or offsets_ppm")
    if offset_hz is not None:
        if not math.isfinite(offset_hz) or offset_hz == 0:
            raise ValueError(f"offset_hz must be off the water line, got {offset_hz!r}")
        ppm = float(offset_hz) / (GAMMA_MHZ_T * field_t)
        return [(ppm, 0.0), (ppm, float(train.b1_ut))]
    offsets = [float(o) for o in offsets_ppm]
    if not offsets or not all(math.isfinite(o) for o in offsets):
        raise ValueError("offsets_ppm needs finite offsets")
    return [(o, float(train.b1_ut)) for o in offsets]
