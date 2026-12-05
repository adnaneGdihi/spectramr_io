"""Write the SLE, repetition-pair and first-drop mask goldens (``test_masks.py``).

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_masks_golden_rep.py``.
The draws are recorded as in ``gen_masks_golden_lines.py`` (whose helpers this imports):

- ``mask_sle_golden.npz``: ``increments``, ``traces``, ``flips``, ``allowed``, ``n_points``,
  ``used``, ``mask``;
- ``mask_rep_golden.npz``: 1-D (``dim`` 1) and 2-D (``dim`` 2) pairs with their permutations and
  drawn angle offsets, and (``dim`` 0) the cold-diffusion first-drop maps of a mask cascade.
"""

from __future__ import annotations

import math
import types

import numpy as np
import torch
from gen_masks_golden_lines import _STATE, _TORCH, LOG, _log, _put, _Recording, _taken, _wrap, save
from spectramr.data.transforms import complementary_rep_masking as crm
from spectramr.data.transforms import rep_mask_patterns as rmp
from spectramr.data.transforms import sle_trajectory as sle
from spectramr.infrastructure.physics.sampling.accelerators.first_drop import _first_drop_map
from spectramr.infrastructure.physics.sampling.registry import RandomCartesianKSpaceAccelerator


def sle_cases(store):
    real = sle.sample_sle_traces

    def traced(*a, **k):
        return _log("traces", real(*a, **k))

    sle.sample_sle_traces = traced
    try:
        for i, (h, w, n_points, banded) in enumerate(
            [(32, 24, 150, False), (40, 40, 400, True), (17, 31, 120, False)]
        ):
            LOG.clear()
            allowed = torch.ones(h, w, dtype=torch.bool)
            if banded:
                allowed[h // 2 - 3 : h // 2 + 3] = False
            gen = torch.Generator().manual_seed(11 + i)
            mask, used = sle.build_sle_budget_mask(
                2.0, (h, w), n_points, allowed=allowed, generator=gen
            )
            flips = np.stack([f < 0.5 for f in LOG["rand"]]).astype(np.uint8)
            _put(
                store,
                i,
                increments=np.stack(LOG["randn"]),
                traces=np.stack(LOG["traces"]),
                flips=flips,
                allowed=allowed.numpy().astype(np.uint8),
                n_points=n_points,
                used=used,
                mask=mask.numpy().astype(np.uint8),
            )
    finally:
        sle.sample_sle_traces = real


def rep_cases(store):
    i = 0
    for w, cf, r in [(64, 0.08, 4.0), (75, 0.1, 3.0), (128, 0.04, 2.0), (90, 0.06, 6.0)]:
        support = torch.ones(w, dtype=torch.bool)
        support[: w // 10] = False
        for mode in sorted(crm.VALID_MODES):
            LOG.clear()
            m1, m2 = crm.draw_rep_masks(
                support, acceleration=r, center_fraction=cf, mode=mode, keys=("s", i)
            )
            _put(
                store,
                i,
                dim=1,
                mode=mode,
                support=support.numpy().astype(np.uint8),
                cf=cf,
                r=r,
                perm1=_taken("randperm"),
                perm2=_taken("randperm", -1)
                if len(LOG.get("randperm", [])) > 1
                else np.zeros(0, np.int64),
                m1=m1.numpy().astype(np.uint8),
                m2=m2.numpy().astype(np.uint8),
            )
            i += 1
    for pattern in ("radial", "spiral"):
        for w, h, cf, r in [(64, 48, 0.08, 4.0), (80, 64, 0.06, 6.0)]:
            support = torch.ones(w, dtype=torch.bool)
            support[-w // 8 :] = False
            for mode in ("complementary", "independent", "same"):
                LOG.clear()
                m1, m2, _ = rmp.draw_rep_masks_2d(
                    pattern,
                    support,
                    h,
                    acceleration=r,
                    center_fraction=cf,
                    mode=mode,
                    keys=("t", i),
                )
                offsets = [float(v[0]) * math.pi for v in LOG.get("rand", [])]
                _put(
                    store,
                    i,
                    dim=2,
                    pattern=pattern,
                    mode=mode,
                    support=support.numpy().astype(np.uint8),
                    h=h,
                    cf=cf,
                    r=r,
                    offsets=np.asarray(offsets),
                    perm=_taken("randperm"),
                    m1=m1.numpy().astype(np.uint8),
                    m2=m2.numpy().astype(np.uint8),
                )
                i += 1
    for h, w in [(32, 24), (33, 40)]:
        acc = RandomCartesianKSpaceAccelerator(num_timesteps=10, max_acceleration=8.0, seed=3)
        masks = np.stack(
            [acc.get_acceleration_mask((h, w), t)[0].numpy() for t in range(10)]
        ).astype(np.uint8)
        owner = types.SimpleNamespace(
            num_timesteps=10,
            accelerator=acc,
            seed=3,
            _nested_cache={},
            acceleration_type="random_cartesian",
            nested_tolerance=0.0,
        )
        fd = _first_drop_map(owner, (1, h, w), torch.device("cpu"))
        _put(store, i, dim=0, masks=masks, first_drop=fd.numpy())
        i += 1


def main() -> None:
    np.random.RandomState = _Recording
    for k in _TORCH:
        setattr(torch, k, _wrap(k))
    stores: dict[str, dict[str, np.ndarray]] = {"sle": {}, "rep": {}}
    try:
        sle_cases(stores["sle"])
        rep_cases(stores["rep"])
    finally:
        np.random.RandomState = _STATE
        for k, fn in _TORCH.items():
            setattr(torch, k, fn)
    save(stores)


if __name__ == "__main__":
    main()
