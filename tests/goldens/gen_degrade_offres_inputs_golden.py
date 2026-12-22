"""Write ``degrade_offres_inputs_golden.npz``: the torch ``offres_blur_noncartesian`` (gan_mri
ddf00a9699) with its tensor arguments, on the 2-D path and per slice of a multislice volume.

Needs a spectraMR tree that still holds the torch kernel. Run from the repository root:
``PYTHONPATH=<spectraMR>/src python tests/goldens/gen_degrade_offres_inputs_golden.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.infrastructure.physics.degradations._common import _generator, derive_axis_seed
from spectramr.infrastructure.physics.degradations.adapters import Fold, per_slice
from spectramr.infrastructure.physics.degradations.catalogue.sequence_offres import (
    degrade_offres_blur_noncartesian,
)
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.per_sample_rng import per_sample_rand

SEED = 20261221
B, C, D, H, W = 2, 2, 3, 14, 11
SPS, SPOKES = 16, 19
THETAS = (0.37, 1.0)


def image(*shape, seed=59):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def b0(*shape, seed=60):
    return (90.0 * np.random.default_rng(seed).standard_normal(shape)).astype(np.float32)


def trajectory():
    """Uniform-angle radial with the echo off centre: neither golden angle nor t = 0 mid-spoke."""
    r = np.linspace(-np.pi, np.pi, SPS)
    a = np.pi * np.arange(SPOKES) / SPOKES
    traj = np.stack([(r * np.cos(a)[:, None]).ravel(), (r * np.sin(a)[:, None]).ravel()])
    times = np.tile(np.linspace(0.0, 3e-3, SPS), SPOKES)
    return traj.astype(np.float32), times.astype(np.float32)


def draws():
    gen = _generator(torch.device("cpu"), derive_axis_seed(SEED, "offres_b0"))
    return per_sample_rand(B, 4, 4, generator=gen, device="cpu").numpy().ravel()


if __name__ == "__main__":
    traj, times = trajectory()
    given = {"trajectory": traj, "readout_times_s": times}
    refs = {"x": image(B, C, H, W), "rand": draws(), **given}
    refs["map_shared"] = b0(1, 1, H, W)
    refs["map_coil"] = b0(B, C, H, W)
    cases = {
        "shared": {"b0_map_hz": refs["map_shared"]},
        "coil": {"b0_map_hz": refs["map_coil"]},
        "traj": given,
        "traj_map": {**given, "b0_map_hz": refs["map_shared"]},
    }
    opts = {"traj": {"samples_per_spoke": SPS}, "traj_map": {"samples_per_spoke": SPS}}
    for name, tensors in cases.items():
        kw = {k: torch.from_numpy(v) for k, v in tensors.items()}
        for theta in THETAS:
            y = degrade_offres_blur_noncartesian(
                torch.from_numpy(refs["x"]), theta, SEED, **kw, **opts.get(name, {})
            )
            refs[f"out__{name}__{theta}"] = y.numpy()
    # Per-slice multislice: slices fold into the channels, the map with them.
    volume, field = image(B, C, D, H, W, seed=61), b0(B, 1, D, H, W, seed=62)
    impl = per_slice(degrade_offres_blur_noncartesian, Fold.SHARED, volume_kwargs=("b0_map_hz",))
    geometry = AcquisitionGeometry(mode=AcquisitionMode.MULTISLICE_2D, voxel_mm=None)
    refs["ms_x"] = volume.reshape(B, C * D, H, W)
    refs["ms_map"] = np.broadcast_to(field, (B, C, D, H, W)).reshape(B, C * D, H, W).copy()
    for theta in THETAS:
        y = impl(torch.from_numpy(volume), theta, SEED, geometry, b0_map_hz=torch.from_numpy(field))
        refs[f"ms_out__{theta}"] = y.numpy().reshape(B, C * D, H, W)
    target = Path(__file__).with_name("degrade_offres_inputs_golden.npz")
    np.savez_compressed(target, **refs)
    print(f"{target}: {len(refs)} arrays")
