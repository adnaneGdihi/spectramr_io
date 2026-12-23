"""The fixture inputs: M4Raw crops, sigpy ESPIRiT maps, masks, and a dense non-Cartesian problem."""

from __future__ import annotations

import os
from importlib.metadata import version

import h5py
import numpy as np
import sigpy.mri.app as mri_app
from _refs import fft2c, ifft2c
from fastmri.data.subsample import RandomMaskFunc

DATABASES = os.environ.get("SPECTRAMR_DATABASES", "/project/johnsson/agdihi/gan_mri/databases")
M4RAW = f"{DATABASES}/m4raw/data_slicechunked/multicoil_train/multicoil_train"
SUBJECT, SLICE = "2022061001", 8
SHAPE, STACK_SHAPE, FOV_SHAPE = (96, 128), (48, 64), (32, 48)


def versions():
    names = ("numpy", "scipy", "sigpy", "PyWavelets", "fastmri", "h5py")
    return {n: version(n) for n in names}


def centre(a, shape):
    h, w = a.shape[-2:]
    top, left = h // 2 - shape[0] // 2, w // 2 - shape[1] // 2
    return np.ascontiguousarray(a[..., top : top + shape[0], left : left + shape[1]])


def lines(profile, height):
    return np.ascontiguousarray(np.broadcast_to(profile, (height, len(profile))), np.float32)


def uniform(width, r, acs=0):
    profile = np.zeros(width, np.float32)
    profile[::r] = 1
    if acs:
        profile[width // 2 - acs // 2 : width // 2 - acs // 2 + acs] = 1
    return profile


def random_lines(width, accel, fraction, seed):
    mask, _ = RandomMaskFunc([fraction], [accel])((1, width, 2), seed=seed)
    return mask.numpy().reshape(-1).astype(np.float32)


def espirit(k):
    app = mri_app.EspiritCalib(
        k, calib_width=24, kernel_width=6, thresh=0.02, crop=0.95, show_pbar=False
    )
    return app.run().astype(np.complex64)


def read(repetition):
    with h5py.File(f"{M4RAW}/{SUBJECT}_T1{repetition:02d}.h5", "r") as f:
        return f["kspace"][SLICE], f["reconstruction_rss"][SLICE]


def radial(shape, spokes=24, readout=24):
    """``(2, M)`` radians per voxel, row 0 on image axis 0; golden-angle spokes."""
    r = np.linspace(-np.pi, np.pi, readout, endpoint=False)
    angle = np.arange(spokes) * np.pi * (np.sqrt(5) - 1) / 2
    return np.stack(
        [np.outer(np.cos(angle), r).ravel(), np.outer(np.sin(angle), r).ravel()]
    ).astype(np.float32)


def ndft(traj, shape):
    grid = np.stack(np.meshgrid(*(np.arange(n) - n / 2 for n in shape), indexing="ij"))
    return np.exp(-1j * traj.astype(np.float64).T @ grid.reshape(2, -1))


def predictable_kspace(coils, shape, seed=0):
    """Noiseless coil k-space ``s_c (*) X`` with random 3 x 3 kernels ``s_c``, circular convolution.

    Every point is then an exact linear combination of its R = 2 neighbours in a 5 x 5 window
    (4 coils x 10 sources against 35 unknown samples of X), away from the grid border.
    """
    rng = np.random.default_rng(seed)

    def normal(*size):
        return rng.standard_normal(size) + 1j * rng.standard_normal(size)

    X, kernels = normal(*shape), normal(coils, 3, 3)
    taps = [(a, b) for a in range(3) for b in range(3)]
    out = [sum(s[a, b] * np.roll(X, (a - 1, b - 1), (0, 1)) for a, b in taps) for s in kernels]
    return np.stack(out).astype(np.complex64)


def build_inputs():
    full, stored_rss = read(1)
    k = centre(full, SHAPE)
    h, w = SHAPE
    out = {"kspace": k, "maps": espirit(k)}
    out["mask_uniform_r2"] = lines(uniform(w, 2), h)
    out["mask_random_r4"] = lines(random_lines(w, 4, 0.08, 0), h)
    out["mask_grappa_r2"] = lines(uniform(w, 2, acs=24), h)

    # image-space crop, so RSS of this k-space equals the same crop of the dataset's stored RSS
    out["fov_kspace"] = fft2c(centre(ifft2c(full), FOV_SHAPE)).astype(np.complex64)
    out["fov_reconstruction_rss"] = centre(stored_rss, FOV_SHAPE).astype(np.float32)

    out["grappa_synthetic_kspace"] = predictable_kspace(len(k), SHAPE)

    stack = np.stack([centre(read(r)[0], STACK_SHAPE) for r in (1, 2, 3)])
    out["stack_kspace"] = stack
    out["stack_maps"] = espirit(stack[0])
    sh, sw = STACK_SHAPE
    out["stack_mask"] = np.stack([lines(random_lines(sw, 3, 0.12, seed), sh) for seed in (1, 2, 3)])
    phi = np.cos(np.pi * (np.arange(3)[:, None] + 0.5) * np.arange(2)[None] / 3)
    out["stack_basis"] = (phi / np.linalg.norm(phi, axis=0)).astype(np.complex64)

    # exact non-uniform DFT of a 16 x 24 crop through two coils
    small = (16, 24)
    maps = centre(out["maps"], small)[:2]
    image = centre((np.conj(out["maps"]) * ifft2c(k)).sum(0), small)
    traj = radial(small)
    E = ndft(traj, small)
    y = np.stack([E @ (s * image).ravel() for s in maps])
    out["nufft_traj"] = traj
    out["nufft_maps"] = maps
    out["nufft_samples"] = y.astype(np.complex64)
    return out
