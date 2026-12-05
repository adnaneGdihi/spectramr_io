"""Throughput of the catalogue degradations: the owner through its binder against ``degrade_into``.

Protocol of the README's degrade throughput tables: input ``(1, 16, 320, 320)`` complex64 (one
slice, 16 coils), θ = 0.6, native draws, median of 20 calls after 3 warm-ups in ms, torch threads
= native threads (1 and 4). Run it twice and report both. Groups name a README table section::

    PYTHONPATH=<wheel>:src python native/profile/degrade_catalogue_bench.py s5 s6
"""

from __future__ import annotations

import statistics
import sys
import time

import numpy as np
import spectramr_native as nat
import torch
from spectramr.data.transforms.sim2rank_sources import SOURCES
from spectramr.infrastructure.physics.degradations import DEGRADATION_REGISTRY
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.spec import VoxelSliceKernel

GEOM = AcquisitionGeometry(mode=AcquisitionMode.SLICE_2D, voxel_mm=None)
SLICE = AcquisitionMode.SLICE_2D
SHAPE = (1, 16, 320, 320)
THETA, MASTER, WARMUP, REPS = 0.6, 7, 3, 20
GROUPS = {
    "s5": (
        "respiratory_motion",
        "local_intermittent_motion",
        "b0_geometric_distortion",
        "chemical_shift",
        "susceptibility",
        "b0_drift",
    ),
    "s6": ("chemical_shift_phase", "magic_angle"),
}


def median_ms(fn) -> float:
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(REPS):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return 1e3 * statistics.median(times)


def main(groups: list[str]) -> None:
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)).astype(np.complex64)
    xt = torch.from_numpy(x)
    out = np.empty_like(x)
    for threads in (1, 4):
        torch.set_num_threads(threads)
        for axis in (a for g in groups for a in GROUPS[g]):
            bound = SOURCES["physics_registry"].bind(axis, {}, {})
            # A VoxelSliceKernel owner reads the geometry's voxel size: native's voxel_mm input.
            voxel = isinstance(
                DEGRADATION_REGISTRY[axis].implementations.get(SLICE), VoxelSliceKernel
            )
            inputs = {"voxel_mm": None} if voxel else None
            with torch.no_grad():
                owner = median_ms(lambda: bound.run(xt, THETA, MASTER, geometry=GEOM, inputs={}))
            native = median_ms(
                lambda: nat.degrade_into(
                    "physics_registry", axis, x, out, THETA, MASTER, inputs=inputs, threads=threads
                )
            )
            print(
                f"{axis:26s} t={threads} owner {owner:8.2f} native {native:8.2f} x{owner / native:5.2f}"
            )


if __name__ == "__main__":
    main(sys.argv[1:] or list(GROUPS))
