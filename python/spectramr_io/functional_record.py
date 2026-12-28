"""What a functional series says beside its samples: its record, the regressors of a GLM and the state of the
blood. SIMULATED data."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

import numpy as np

from spectramr_io.functional_layout import PHYSIO_WEIGHT
from spectramr_io.functional_paradigm import Rest, hrf_kernel, region_courses, task_response
from spectramr_io.functional_tissue import OTHER_3T, R2_PRIME_3T

__all__ = ["blood_courses", "design", "series_record"]

#: What of the record is assumed rather than measured.
_ASSUMED = (
    "functional.amplitude_per_s", "functional.hrf", "r2_prime_per_s_3t", "physio_weight",
    "nuisance sizes", "linear field scaling of R2* and R2'",
)  # fmt: skip


def blood_courses(state: Any, device: Any) -> dict[str, Any] | None:
    import torch

    if state is None:
        return None
    return {
        name: torch.as_tensor(getattr(state, name)[..., -1, :], dtype=torch.float32, device=device)
        for name in ("flow", "volume", "deoxyhaemoglobin")
    }


def design(spec: Any, conditions: list[int], at_echo: np.ndarray) -> np.ndarray:
    if isinstance(spec.paradigm, Rest):
        # The shared fluctuation of each network: the mean course of its regions.
        courses = region_courses(spec.paradigm, spec.hrf, conditions, at_echo, spec.seed)
        of = np.asarray(conditions)
        nets = range(spec.paradigm.networks)
        return np.stack([courses[..., of == n].mean(-1) for n in nets], -1)
    kernel = hrf_kernel(spec.hrf)
    return np.stack([task_response(e, kernel, at_echo) for e in spec.paradigm], -1)


def series_record(
    protocol: Any, spec: Any, nuisance: Any, slices: int, order: int, worst: float,
    r2_prime: Any, method: str, field: str,
) -> dict:  # fmt: skip
    given = asdict(replace(spec, masks=None))
    given["masks"] = None if spec.masks is None else "given"
    return {
        "simulated": "SIMULATED",
        "protocol": asdict(protocol),
        "slices": slices,
        "volume_s": protocol.volume_s(slices),
        "functional": given,
        "paradigm_kind": "rest" if isinstance(spec.paradigm, Rest) else "task",
        "nuisance": asdict(nuisance),
        "r2_prime": r2_prime,
        # Of "published", for the tissues whose T2* was not measured.
        "r2_prime_per_s_3t": {**R2_PRIME_3T, "other": OTHER_3T} if r2_prime else None,
        "physio_weight": PHYSIO_WEIGHT,
        "taylor_order": order,
        "taylor_bound": worst,
        "method": method,
        "field": field,
        "assumptions": list(_ASSUMED),
    }
