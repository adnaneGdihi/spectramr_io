"""Time the timestep masks against the owner's per-sample loops, median of warm reps.

    PYTHONPATH=<wheel>:<owner src> python profile/bench_masks_t.py cpu
    PYTHONPATH=<wheel>:<owner src> python profile/bench_masks_t.py cuda

Owner dynamic path (``_generate_batch_masks_dynamic``): one host read of the timesteps, then per
sample a seed mutation and ``generate_acceleration_mask``, a stack and a copy to the device.
Owner fixed cascade (``MaskTableCache``): ``T`` calls of ``generate_acceleration_mask`` once per
(pattern, shape). Native: ``timestep_masks`` / ``cascade`` returning the same tensors on the device.
"""

import statistics
import sys
import time

import torch
from spectramr.infrastructure.training.utils.kspace_masks import KSpaceMaskGenerator
from spectramr_io import masks_t

DEV = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
T, HW = 100, (256, 256)
BATCHES = (8, 32)
FAMILIES = {
    "uniform_cartesian": ({"center_fraction": 0.08, "line_axis": "y"}, "uniform_cartesian"),
    "variable_density_1d": (
        {"center_fraction": 0.08, "line_axis": "y", "density_power": 2.0},
        "variable_density_1d",
    ),
    "variable_density": ({"core_fraction": 0.04, "density_power": 2.0}, "variable_density"),
}
OWNER_KW = {
    "uniform_cartesian": {"center_fraction": 0.08},
    "variable_density_1d": {"center_fraction": 0.08, "density_power": 2.0},
    "variable_density": {"center_fraction": 0.04, "density_power": 2.0},
}


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def med(fn, reps=7, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def owner_dynamic(gen, name, steps, seeds):
    acc = gen._get_accelerator(name)
    inner = acc.accelerator
    row = steps.detach().reshape(-1).long()
    host = row.cpu().tolist()
    saved = acc.enforce_nested
    acc.enforce_nested = False
    out = []
    try:
        for i, s in enumerate(seeds):
            inner.seed = s
            out.append(gen.generate_acceleration_mask(host[i], HW, pattern=name))
    finally:
        acc.enforce_nested = saved
    return torch.stack(out).to(DEV)


def owner_cascade(gen, name):
    return torch.stack([gen.generate_acceleration_mask(t, HW, pattern=name) for t in range(T)]).to(
        DEV
    )


for fam, (params, owner_name) in FAMILIES.items():
    gen = KSpaceMaskGenerator(
        T,
        default_pattern=owner_name,
        accelerator_kwargs={"max_acceleration": 8.0, "seed": 0, **OWNER_KW[fam]},
    )
    sched = {"num_timesteps": T, "max_acceleration": 8.0}
    for b in BATCHES:
        steps = torch.randint(0, T, (b,), device=DEV)
        seeds = list(range(1, b + 1))
        o = med(lambda: owner_dynamic(gen, owner_name, steps, seeds), reps=3, warm=1)
        n = med(
            lambda: masks_t.timestep_masks(
                fam, params, sched, steps, seed=0, indices=seeds, shape=HW, device=DEV
            )
        )
        print(
            f"BENCH {DEV.type} dynamic {fam} B={b}: owner {o * 1e3:.2f} ms "
            f"native {n * 1e3:.2f} ms x{o / n:.1f}",
            flush=True,
        )
    o = med(lambda: owner_cascade(gen, owner_name), reps=3, warm=1)
    n = med(lambda: masks_t.cascade(fam, params, sched, seed=0, shape=HW, device=DEV))
    print(
        f"BENCH {DEV.type} cascade T={T} {fam}: owner {o * 1e3:.2f} ms "
        f"native {n * 1e3:.2f} ms x{o / n:.1f}",
        flush=True,
    )
