"""Write ``masks_t_golden.npz``: the owner's mask at every timestep of a ladder, with its draws.

Run: ``PYTHONPATH=<owner src> python tests/goldens/gen_masks_golden_t.py``.

Each case builds the real accelerator with a schedule and calls ``get_acceleration_mask(t)`` for
``t = 0 .. T-1`` with its draws recorded (``gen_masks_golden.recording``). The test replays the
draws through ``timestep_masks_into`` from the nominal parameters and the schedule alone, so the
fraction and the ACS width at every ``t`` must come from the native ladder to match the owner.

``{i}_family``, ``{i}_params`` (nominal, without the scheduled ``fraction`` fields) and
``{i}_sched`` (JSON), ``{i}_R`` (the owner's ``get_acceleration_factor`` per ``t``),
``{i}_masks`` (uint8 ``(T, H, W)``), and per draw kind ``{i}_{kind}`` (concatenated int64) with
``{i}_{kind}_len`` (per-``t`` lengths).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from gen_masks_golden import CASES, native_case, recording
from spectramr.infrastructure.physics.sampling.registry import (
    _ACCELERATOR_REGISTRY,
    _resolve_accelerator_cls,
)

HERE = Path(__file__).parent
T = 10
SHAPES = [(33, 40), (32, 24)]
LADDERS = [
    {"acceleration_schedule": "linear"},
    {
        "acceleration_schedule": "exponential",
        "base_acceleration": 2.0,
        "min_center_fraction": 0.02,
    },
    {"acceleration_schedule": "power_law", "schedule_power": 3.0},
    {"acceleration_schedule": "step", "acceleration_range": [2.0, 4.0, 8.0]},
    {"acceleration_schedule": "step", "base_acceleration": 2.0},
]
SCHEDULED = ("fraction", "current_center_fraction")
KINDS = ("ranking", "perm", "budget")


def _sched(acc, explicit_range: bool) -> dict:
    return {
        "acceleration_schedule": acc.acceleration_schedule,
        "num_timesteps": T,
        "max_acceleration": float(acc.max_acceleration),
        "base_acceleration": float(acc.base_acceleration),
        "schedule_power": float(acc.schedule_power),
        "acceleration_range": [float(r) for r in acc.acceleration_range]
        if explicit_range
        else None,
        "min_center_fraction": acc.min_center_fraction,
    }


def main() -> None:
    payload: dict[str, np.ndarray] = {}
    i = 0
    for k, (name, kwargs) in enumerate(CASES):
        cls = _resolve_accelerator_cls(_ACCELERATOR_REGISTRY[name], name)
        for h, w in SHAPES:
            for ladder in LADDERS:
                kw = {"num_timesteps": T, "max_acceleration": 8.0} | kwargs | ladder
                if name not in ("partial_fourier", "low_pass"):
                    kw["seed"] = 100 + k
                try:
                    acc = cls(**kw)
                except ValueError:
                    continue  # a floor the ladder's top rung cannot hold
                masks, family, params, draws = [], None, None, {d: [] for d in KINDS}
                for t in range(T):
                    # A fresh instance per rung: families memoise their ranking after the first call
                    # and a cached call draws nothing, which is nothing to replay.
                    at = cls(**kw)
                    with recording(at) as rec:
                        masks.append(
                            at.get_acceleration_mask((h, w), t)[0].numpy().astype(np.uint8)
                        )
                    if name in ("uniform_cartesian", "equispaced"):
                        at._current_center_fraction(t, at.center_fraction)
                    family, p, d = native_case(name, at, rec)
                    if name in ("uniform_cartesian", "equispaced"):
                        p["center_fraction"] = at.center_fraction
                    p = {a: b for a, b in p.items() if a not in SCHEDULED}
                    if params is not None and name != "low_pass":
                        assert p == params, (name, t, p, params)
                    params = p
                    for kind in KINDS:
                        draws[kind].append(np.asarray(d.get(kind, np.zeros(0)), np.int64))
                if name == "low_pass":
                    params = {}
                payload[f"{i}_family"] = np.array(family)
                payload[f"{i}_params"] = np.array(json.dumps(params))
                payload[f"{i}_sched"] = np.array(
                    json.dumps(_sched(acc, "acceleration_range" in ladder))
                )
                payload[f"{i}_R"] = np.array([acc.get_acceleration_factor(t) for t in range(T)])
                payload[f"{i}_masks"] = np.stack(masks)
                for kind in KINDS:
                    payload[f"{i}_{kind}"] = np.concatenate(draws[kind])
                    payload[f"{i}_{kind}_len"] = np.array([len(x) for x in draws[kind]], np.int64)
                i += 1
    np.savez_compressed(HERE / "masks_t_golden.npz", **payload)
    print(f"wrote {i} ladder cases")


if __name__ == "__main__":
    main()
