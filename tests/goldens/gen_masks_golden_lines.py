"""Write the line, trajectory, SLE, repetition and first-drop mask goldens (``test_masks.py``).

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_masks_golden_lines.py``.

The owners run with their draws recorded (``np.random.RandomState.choice``/``shuffle`` through a
recording subclass, ``torch.randperm``/``multinomial``/``rand``/``randn`` and
``sle_trajectory.sample_sle_traces`` by wrapping), and each case stores the draws next to the
owner's output. Files (one case ``i`` per owner call, keys ``{i}_<name>``):

- ``mask_lines_golden.npz``: ``kind``, ``params`` (JSON), ``lines``/``chosen``/``shuffled``/
  ``extra`` (int64), ``out`` (uint8 ``(n,)``) — MaskGenerator line types and the loader lines;
- ``mask_traj_golden.npz``: ``kind``, ``h``, ``w``, ``traj`` (float32 ``(2, N)``), ``rows``,
  ``cols``, ``quantum``, ``params``, and for the accelerator rungs ``core``, ``fraction``, ``mask``;
- ``mask_sle_golden.npz`` and ``mask_rep_golden.npz``: written by ``gen_masks_golden_rep.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from spectramr.data.transforms.tio_physics import PhysicsInformedMasking
from spectramr.infrastructure.physics.sampling import MaskGenerator
from spectramr.infrastructure.physics.sampling.accelerators import trajectory as acc_traj
from spectramr.infrastructure.physics.sampling.accelerators.trajectory import (
    RadialKSpaceAccelerator,
    SpiralKSpaceAccelerator,
)
from spectramr.infrastructure.physics.trajectories import (
    TrajectoryFactory,
    default_spiral_samples_per_arm,
)
from spectramr.infrastructure.physics.trajectory_ladder import (
    golden_radial_ordering,
    golden_spiral_ordering,
)

HERE = Path(__file__).parent
LOG: dict[str, list[np.ndarray]] = {}
_TORCH = {k: getattr(torch, k) for k in ("randperm", "multinomial", "rand", "randn")}
_STATE = np.random.RandomState


def _log(kind, value):
    LOG.setdefault(kind, []).append(np.asarray(value).copy())
    return value


class _Recording(_STATE):
    def choice(self, *a, **k):
        return _log("choice", super().choice(*a, **k))

    def shuffle(self, x):
        super().shuffle(x)
        _log("shuffle", x)


def _wrap(name):
    return lambda *a, **k: _log(name, _TORCH[name](*a, **k))


def _taken(kind, at=0):
    seen = LOG.get(kind, [])
    return np.asarray(seen[at], np.int64) if seen else np.zeros(0, np.int64)


def _put(store, i, **kv):
    for k, v in kv.items():
        store[f"{i}_{k}"] = np.array(json.dumps(v)) if isinstance(v, dict) else np.asarray(v)


def line_cases(store):
    i = 0
    kinds = [
        ("uniform_cartesian", "cartesian", {"center_fraction": 0.08, "decay_power": 2.0}),
        ("cartesian_lines", "cartesian", {"center_fraction": 0.1, "decay_power": 3.0}),
        ("equispaced", "equispaced", {"center_fraction": 0.08}),
        ("gaussian", "gaussian", {"center_fraction": 0.08, "std_scale": 2.5}),
        ("random", "random", {"center_fraction": 0.08, "min_gap": 2}),
        ("random", "random", {"center_fraction": 0.04, "min_gap": 5}),
        ("variable_density", "variable_density", {"center_fraction": 0.1, "density_power": 1.5}),
        ("cartesian_peripheral", "peripheral", {"center_skip_fraction": 0.08}),
    ]
    for owner, kind, kw in kinds:
        for n, r in [(64, 4.0), (75, 3.0), (128, 8.0), (33, 2.5), (40, 1.5)]:
            LOG.clear()
            out = MaskGenerator(seed=7 + i).generate_mask(owner, (n, 9), r, **kw)
            draws = (
                {"lines": _taken("choice")}
                if kind != "random"
                else {"shuffled": _taken("shuffle"), "extra": _taken("choice")}
            )
            _put(
                store,
                i,
                kind=kind,
                params=kw | {"acceleration": r},
                out=out[:, 0].numpy().astype(np.uint8),
                **draws,
            )
            i += 1
    for pattern in (None, "variable_density_1d"):
        for n, cf, r in [(256, 0.08, 4.0), (255, 0.08, 3.5), (64, 0.0, 8.0), (61, 0.1, 2.0)]:
            LOG.clear()
            pim = PhysicsInformedMasking(
                acceleration=r, center_fraction=cf, mask_direction="y", sampling_pattern=pattern
            )
            out = pim._generate_mask(n, 5)[:, 0].numpy().astype(np.uint8)
            k = int(n * cf)
            outer = n - (min(n, n // 2 + k // 2) - max(0, n // 2 - k // 2))
            chosen = _taken("multinomial") if pattern else _taken("randperm")[: int(outer / r)]
            params = {"center_fraction": cf, "acceleration": r} | (
                {"density_power": 2.0} if pattern else {}
            )
            _put(store, i, kind="loader", params=params, out=out, chosen=chosen)
            i += 1
    return i


def traj_cases(store):
    i = 0
    for h, w in [(32, 24), (33, 40)]:
        for kind, (t, q), params in [
            ("golden_radial", golden_radial_ordering(h, w), {}),
            (
                "golden_spiral",
                golden_spiral_ordering(h, w, num_turns=4.0, samples_per_arm=1024),
                {"num_turns": 4.0, "samples_per_arm": 1024},
            ),
            (
                "radial",
                TrajectoryFactory.get_radial_trajectory(
                    im_size=(h, h), num_spokes=h // 4, golden_angle=False
                ),
                {"num_spokes": h // 4, "samples_per_spoke": h, "golden_angle": False},
            ),
            (
                "spiral",
                TrajectoryFactory.get_spiral_trajectory(im_size=(h, h), num_arms=12),
                {
                    "num_arms": 12,
                    "num_turns": 4.0,
                    "samples_per_arm": default_spiral_samples_per_arm((h, h)),
                    "golden_angle": False,
                },
            ),
        ]:
            rows, cols = MaskGenerator.trajectory_bin_indices(t, h, w)
            mask = MaskGenerator()._rasterize_trajectory(t, (h, w)).numpy().astype(np.uint8)
            _put(
                store,
                i,
                kind=kind,
                h=h,
                w=w,
                traj=t.float().numpy(),
                rows=rows.numpy().astype(np.int16),
                cols=cols.numpy().astype(np.int16),
                quantum=q if isinstance(q, int) else 1,
                params=params,
                mask=mask,
            )
            i += 1
        for cls in (RadialKSpaceAccelerator, SpiralKSpaceAccelerator):
            for step in (3, 9):
                acc = cls(num_timesteps=10, max_acceleration=8.0)
                mask = acc.get_acceleration_mask((h, w), step)[0].numpy().astype(np.uint8)
                rows, cols, _, _, q, core = LADDER[-1]
                _put(
                    store,
                    i,
                    kind="ladder",
                    h=h,
                    w=w,
                    rows=rows.numpy().astype(np.int16),
                    cols=cols.numpy().astype(np.int16),
                    quantum=q,
                    core=core.reshape(h, w).numpy().astype(np.uint8),
                    fraction=acc._target_sampling_fraction(step),
                    mask=mask,
                    params={},
                )
                i += 1
    return i


LADDER: list[tuple] = []


class _Ladder(acc_traj.NestedTrajectoryLadder):
    def __init__(self, *a, **k):
        LADDER.append(a[:6])
        super().__init__(*a, **k)


def save(stores: dict[str, dict[str, np.ndarray]]) -> None:
    for name, payload in stores.items():
        np.savez_compressed(HERE / f"mask_{name}_golden.npz", **payload)
        print(name, len({k.split("_")[0] for k in payload}), "cases")


def main() -> None:
    np.random.RandomState = _Recording
    acc_traj.NestedTrajectoryLadder = _Ladder
    for k in _TORCH:
        setattr(torch, k, _wrap(k))
    stores: dict[str, dict[str, np.ndarray]] = {"lines": {}, "traj": {}}
    try:
        line_cases(stores["lines"])
        traj_cases(stores["traj"])
    finally:
        np.random.RandomState = _STATE
        for k, fn in _TORCH.items():
            setattr(torch, k, fn)
    save(stores)


if __name__ == "__main__":
    main()
