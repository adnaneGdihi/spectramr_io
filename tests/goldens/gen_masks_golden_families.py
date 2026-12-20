"""Write ``masks_families_golden.npz``: the owner's radial, golden_angle, spiral, poisson_disk and
multi_mask masks at every timestep of a ladder, with the draws they consumed.

Run: ``PYTHONPATH=<gan_mri dev src> python tests/goldens/gen_masks_golden_families.py``.

``{i}_family`` / ``{i}_params`` (nominal) / ``{i}_sched`` (JSON), ``{i}_R`` (the owner's
``get_acceleration_factor`` per ``t``), ``{i}_masks`` (uint8 ``(T, H, W)``). The trajectory
families record ``{i}_ranking``, the flat grid bin of every sample of the owner's ordering (one
array for every ``t``); poisson_disk its master pattern (``{i}_ranking``) and the top-up
permutation of every rung (``{i}_budget`` with ``{i}_budget_len``); multi_mask the permutations of
the sub-accelerator each rung used (``{i}_perm``, ``{i}_budget``, with ``_len``). A ladder the
owner refuses at build time is a case with ``{i}_refused`` and no masks.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from gen_masks_golden import native_case, recording
from gen_masks_golden_t import LADDERS, SCHEDULED, T, _sched
from spectramr.infrastructure.physics.sampling import MaskGenerator
from spectramr.infrastructure.physics.sampling.registry import (
    _ACCELERATOR_REGISTRY,
    _resolve_accelerator_cls,
)
from spectramr.infrastructure.physics.trajectory_ladder import (
    golden_radial_ordering,
    golden_spiral_ordering,
)

HERE = Path(__file__).parent
SHAPES = [(33, 40), (32, 24)]
CASES = [
    ("radial", {"center_fraction": 0.04}),
    ("golden_angle", {"center_fraction": 0.0325}),
    ("spiral", {"center_fraction": 0.04, "num_turns": 4.0, "samples_per_arm": 256}),
    ("spiral", {"center_fraction": 0.02, "num_turns": 2.5, "samples_per_arm": 512}),
    ("poisson_disk", {"center_fraction": 0.04}),
    ("poisson_disk", {"center_fraction": 0.0, "min_radius": 3, "max_density": 0.5}),
    ("poisson_disk", {"center_fraction": 0.08, "min_density": 0.3, "max_density": 0.2}),
    ("multi_mask", {"center_fraction": 0.08}),
    ("multi_mask", {"center_fraction": 0.1, "min_center_fraction": 0.04}),
]
TRAJ = ("radial", "golden_angle", "spiral")


def _flat_bins(acc, name, h, w):
    if name == "spiral":
        traj, _ = golden_spiral_ordering(
            h, w, num_turns=acc.num_turns, samples_per_arm=acc.samples_per_arm
        )
    else:
        traj, _ = golden_radial_ordering(h, w)
    rows, cols = MaskGenerator.trajectory_bin_indices(traj, h, w)
    return (rows * w + cols).numpy().astype(np.int64)


def _params(name, kwargs, acc):
    keys = ("center_fraction", "num_turns", "samples_per_arm", "min_radius", "max_density")
    p = {k: kwargs[k] for k in keys if k in kwargs}
    if name == "poisson_disk":
        p |= {"min_radius": acc.min_radius, "center_fraction": acc.center_fraction}
        p["max_density"] = kwargs.get("max_density", 1.0)
        if "min_density" in kwargs:
            p["min_density"] = kwargs["min_density"]
    if name == "multi_mask":
        p = {"center_fraction": kwargs["center_fraction"]}
    return {k: v for k, v in p.items() if k not in SCHEDULED}


def _owner_case(name, kw, h, w):
    cls = _resolve_accelerator_cls(_ACCELERATOR_REGISTRY[name], name)
    acc = cls(**kw)
    sub = acc.accelerator_y if name == "multi_mask" else acc
    masks, perm, budget = [], [], []
    for t in range(T):
        target = sub
        if name == "multi_mask":
            target = acc.accelerator_y if t % 2 == 0 else acc.accelerator_x
        with recording(target) as rec:
            masks.append(acc.get_acceleration_mask((h, w), t)[0].numpy().astype(np.uint8))
        if name == "multi_mask":
            _, _, d = native_case("uniform_cartesian", target, rec)
            perm.append(np.asarray(d.get("perm", np.zeros(0)), np.int64))
            budget.append(np.asarray(d.get("budget", np.zeros(0)), np.int64))
        elif name == "poisson_disk":
            budget.append(rec.get("randperm", "budget"))
    return acc, sub, masks, perm, budget


def main() -> None:
    payload: dict[str, np.ndarray] = {}
    i = 0
    for k, (name, kwargs) in enumerate(CASES):
        for h, w in SHAPES:
            for ladder in LADDERS:
                kw = {"num_timesteps": T, "max_acceleration": 8.0} | kwargs | ladder
                if name in ("poisson_disk", "multi_mask"):
                    kw["seed"] = 100 + k
                cls = _resolve_accelerator_cls(_ACCELERATOR_REGISTRY[name], name)
                refused = False
                try:
                    acc = cls(**kw)
                except ValueError:
                    refused, acc = True, None
                if refused:
                    ref = cls.__new__(cls)  # the schedule still describes the case
                    sub = None
                    probe = _resolve_accelerator_cls(_ACCELERATOR_REGISTRY["nested"], "nested")
                    sched = _sched(probe(**{"num_timesteps": T, "max_acceleration": 8.0} | ladder), "acceleration_range" in ladder)  # fmt: skip
                    payload[f"{i}_refused"] = np.array(1)
                    params = {a: b for a, b in kwargs.items() if a != "min_density"}
                    del ref
                else:
                    acc, sub, masks, perm, budget = _owner_case(name, kw, h, w)
                    sched_src = sub if name == "multi_mask" else acc
                    sched = _sched(sched_src, "acceleration_range" in ladder)
                    params = _params(name, kwargs, sub)
                    payload[f"{i}_R"] = np.array([sched_src.get_acceleration_factor(t) for t in range(T)])  # fmt: skip
                    payload[f"{i}_masks"] = np.stack(masks)
                    if name in TRAJ:
                        payload[f"{i}_ranking"] = _flat_bins(acc, name, h, w)
                    if name == "poisson_disk":
                        pts = acc._get_master_pattern(h, w, torch.device("cpu"))
                        payload[f"{i}_ranking"] = np.array([y * w + x for y, x in pts], np.int64)
                    for kind, v in (("perm", perm), ("budget", budget)):
                        if v:
                            payload[f"{i}_{kind}"] = np.concatenate(v) if any(len(x) for x in v) else np.zeros(0, np.int64)  # fmt: skip
                            payload[f"{i}_{kind}_len"] = np.array([len(x) for x in v], np.int64)
                payload[f"{i}_family"] = np.array(name)
                payload[f"{i}_params"] = np.array(json.dumps(params))
                payload[f"{i}_sched"] = np.array(json.dumps(sched))
                payload[f"{i}_shape"] = np.array([h, w])
                i += 1
    np.savez_compressed(HERE / "masks_families_golden.npz", **payload)
    print(f"wrote {i} family cases")


if __name__ == "__main__":
    main()
