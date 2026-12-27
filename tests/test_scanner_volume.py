"""3-D acquisition over a stack of layers against an independent float64 sum. SIMULATED data."""

import dataclasses
import math

import numpy as np
import pytest
import torch
from _error_problems import HEAD, blob_maps, cells, dense, relative, volume_lines
from spectramr_io.scanner_errors import Motion, ScannerErrors
from spectramr_io.scanner_twin import play
from spectramr_io.scanner_volume import play_volume

N, NZ, SLAB = 8, 4, 40.0


def layers(per, *, profile=True, rot=None):
    """Blobs whose density and place change along z."""
    out = []
    count = NZ * per
    for i in range(count):
        z = (i + 0.5) / per - NZ // 2 - 0.5
        d = (0.006 * z, -0.004 * z) if profile else (0.0, 0.0)
        maps = blob_maps(N, d=d, rot=rot)
        maps.slice_mm = SLAB / count
        if profile:
            maps.pd = maps.pd * float(math.exp(-(z**2) / 2))
        out.append(maps)
    return out


def z_of(per):
    return [((i + 0.5) / per - NZ // 2 - 0.5) * SLAB / NZ * 1e-3 for i in range(NZ * per)]


def run(seq, stack, scanner=HEAD, **kw):
    return play_volume(seq, stack, scanner, matrix=(NZ, N, N), slab_mm=SLAB,
                       noise_seed=kw.pop("noise_seed", None), **kw)  # fmt: skip


def test_the_volume_is_the_dense_sum_with_fields_that_change_along_z():
    per = 2
    seq, stack = volume_lines(NZ, N, SLAB * 1e-3), layers(per)
    y, x = np.meshgrid(cells(N), cells(N), indexing="ij")
    z = np.array(z_of(per))[:, None, None]
    b0 = (300 * x + 2000 * z).astype(np.float32)
    b1 = (1 - 5 * z + 0 * x).astype(np.float32)
    coils = np.stack([1 + 4 * x + 15j * z + 0 * y, 1j * y * 5 + 0.5 - 10 * z + 0 * x]).astype(
        np.complex64
    )
    scanner = dataclasses.replace(
        HEAD, n_coils=2, b0_hz=torch.from_numpy(b0), b1_scale=torch.from_numpy(b1),
        coil_maps=torch.from_numpy(coils),
    )  # fmt: skip
    out = run(seq, stack, scanner)
    pd = np.stack([m.pd.numpy() for m in stack]).astype(float)
    dz = SLAB / NZ / per * 1e-3
    want = dense(out, n=N, pd=pd, t2_ms=30.0, flip=60.0, b1=b1.astype(float),
                 f_hz=b0.astype(float), coils=coils.astype(complex), z_m=z_of(per), dz_m=dz,
                 weight=dz / (SLAB * 1e-3 / NZ) / math.sqrt(NZ))  # fmt: skip
    assert relative(out.signal, want) < 2e-4


def test_a_slab_uniform_in_z_is_the_2d_slice_in_the_kz_zero_plane():
    seq, stack = volume_lines(NZ, N, SLAB * 1e-3), layers(1, profile=False)
    out = run(seq, stack).signal[0].numpy().reshape(NZ, N, N)
    flat = blob_maps(N)
    flat.slice_mm = SLAB / NZ
    plane = volume_lines(1, N, SLAB * 1e-3)
    two = play(plane, flat, HEAD, matrix=(N, N), noise_seed=None).signal[0].numpy().reshape(N, N)
    assert relative(out[NZ // 2], two * math.sqrt(NZ)) < 1e-5
    rest = np.delete(out, NZ // 2, axis=0)
    assert np.abs(rest).max() < 1e-5 * np.abs(out[NZ // 2]).max()


def test_motion_through_the_plane():
    per = 4
    seq, stack = volume_lines(NZ, N, SLAB * 1e-3), layers(per)
    t = NZ * N
    still = run(seq, stack)
    shift = np.tile([0.0, 0.0, 3.0], (t, 1))
    moved = run(
        seq, stack, dataclasses.replace(HEAD, errors=ScannerErrors(motion=Motion(shift, 0 * shift)))
    )
    phase = np.exp(-2j * math.pi * still.k[:, 2] * 3e-3)
    assert relative(moved.signal[0], still.signal[0].numpy() * phase) < 2e-5
    assert relative(moved.signal[0], still.signal[0]) > 0.05


def test_noise_is_that_of_the_whole_acquisition_and_the_layer_count_is_checked():
    seq, stack = volume_lines(NZ, N, SLAB * 1e-3), layers(1)
    clean = run(seq, stack).signal
    noisy = run(seq, stack, noise_seed=2)
    std = float((noisy.signal - clean).real.std())
    assert abs(std / noisy.noise_std[0] - 1) < 0.1
    voxel = 224 / N * 224 / N * SLAB / NZ
    want = 1 / (12.0 * voxel * math.sqrt(NZ * N * N * 20e-6))
    snr_gain = noisy.noise_std[0] / want
    assert 0 < snr_gain <= 1.0001
    with pytest.raises(ValueError, match="whole number"):
        run(seq, stack[:3])
    with pytest.raises(ValueError, match="are not"):
        play_volume(seq, stack, HEAD, matrix=(NZ, N, N), slab_mm=SLAB * 2, noise_seed=None)
