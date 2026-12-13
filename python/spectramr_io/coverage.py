"""Which backend runs each tensor op: the op table ``dispatch.op`` reads and the CUDA ratchet.

Ruling 2026-12-11: every op has a CPU path and a CUDA path. ``TENSOR_OPS`` maps an op name
(``family`` for the existing ones, ``family:op`` for new ones) to the entry of each backend: a
``_native`` function name, or a callable of ``op_entries``. ``MISSING_CUDA`` lists the ops that
still lack a CUDA path, each with its reason, and ``CEILING`` caps its size: the list only shrinks, and ``CEILING`` only moves down.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr_io import area_entries, coil_entries, op_entries, window_entries

TENSOR_OPS: dict[str, dict[str, Any]] = {
    "reorient": {"cpu": op_entries.reorient_cpu, "cuda": op_entries.reorient_cuda},
    "noise_fit": {"cpu": op_entries.noise_fit_cpu, "cuda": op_entries.noise_fit_cuda},
    "nex_average": {"cpu": op_entries.nex_cpu, "cuda": op_entries.nex_cuda},
    # The coil noise fit is the ``noise_fit`` row above (one owner); there is no ``coils:noise_fit``.
    "coils:power_iter": {"cpu": coil_entries.power_iter_cpu, "cuda": coil_entries.power_iter_cuda},
    "coils:calibrated_maps": {
        "cpu": coil_entries.calibrated_cpu,
        "cuda": coil_entries.calibrated_cuda,
    },
    "coils:espirit": {"cpu": coil_entries.calibrated_cpu},
    "window:extract": {"cpu": window_entries.extract_cpu, "cuda": window_entries.extract_cuda},
    "window:weight": {"cpu": window_entries.weight_cpu, "cuda": window_entries.weight_cuda},
    "window:accumulate": {
        "cpu": window_entries.accumulate_cpu,
        "cuda": window_entries.accumulate_cuda,
    },
    "window:finish": {"cpu": window_entries.finish_cpu, "cuda": window_entries.finish_cuda},
    "resample:area": {"cpu": area_entries.area_cpu, "cuda": area_entries.area_cuda},
    "resample:grid": {"cpu": "resample_grid"},
    "resample:interpolate": {"cpu": "resample_interpolate"},
    "resample:grid_sample": {"cpu": "resample_grid_sample"},
}

MISSING_CUDA: dict[str, str] = {
    "coils:espirit": "S4-F: function entry over #39's ESPIRiT stage kernels",
    "resample:grid": "S4-E: function binding over the Resample stage kernels",
    "resample:interpolate": "P5-driven, after S4-E",
    "resample:grid_sample": "P5-driven, after S4-E",
}

CEILING = 4


def violations(
    ops: Mapping[str, Mapping[str, Any]] = TENSOR_OPS,
    missing: Mapping[str, str] = MISSING_CUDA,
    ceiling: int = CEILING,
) -> list[str]:
    """What breaks the ratchet: an op without CUDA and without a row, a row for an op that has
    a CUDA path (or none at all), a row with no reason, or more rows than ``ceiling``."""
    bad = [f"{o}: no CUDA entry and no MISSING_CUDA row" for o, p in ops.items()
           if "cuda" not in p and o not in missing]
    bad += [f"{o}: listed in MISSING_CUDA but has a CUDA path" for o in missing
            if "cuda" in ops.get(o, {})]
    bad += [f"{o}: listed in MISSING_CUDA but not in TENSOR_OPS" for o in missing if o not in ops]
    bad += [f"{o}: MISSING_CUDA row without a reason" for o, why in missing.items() if not why]
    bad += [f"{o}: no cpu entry" for o, p in ops.items() if "cpu" not in p]
    if len(missing) > ceiling:
        bad.append(f"MISSING_CUDA holds {len(missing)} rows, over the ceiling {ceiling}")
    return bad
