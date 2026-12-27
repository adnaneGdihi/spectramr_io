"""The scanner errors, the volume and the dielectric maps on CUDA against the CPU. SIMULATED."""

import dataclasses

import numpy as np
import pytest
import torch
from _error_problems import HEAD, blob_maps, gradient_lines, relative, selective, volume_lines
from spectramr_io import scanner_fields as sf
from spectramr_io.scanner_errors import Motion, ScannerErrors
from spectramr_io.scanner_twin import play
from spectramr_io.scanner_volume import play_volume

if not torch.cuda.is_available():
    pytest.skip("no CUDA device", allow_module_level=True)

N = 16


def move(maps):
    return dataclasses.replace(
        maps, **{n: getattr(maps, n).cuda() for n in ("t1_ms", "t2_ms", "pd", "adc", "ppm")}
    )


def both(seq, maps, scanner, errors, seed=5, **kw):
    scanner = dataclasses.replace(scanner, errors=errors)
    on = {k: v.cuda() for k, v in vars(scanner).items() if isinstance(v, torch.Tensor)}
    a = play(seq, maps, scanner, matrix=(N, N), noise_seed=seed, **kw)
    b = play(
        seq, move(maps), dataclasses.replace(scanner, **on), matrix=(N, N), noise_seed=seed, **kw
    )
    assert b.signal.is_cuda
    return a.signal, b.signal.cpu()


def test_motion_gradient_errors_and_fields_agree():
    rng = np.random.default_rng(1)
    shift = np.zeros((N, 3))
    turn = np.zeros((N, 3))
    shift[:, :2] = rng.uniform(-5, 5, (N, 2))
    turn[:, 2] = rng.uniform(-10, 10, N)
    where = sf.positions((2 * N, 2 * N), (N, N), (224.0, 224.0))
    scanner = dataclasses.replace(
        HEAD, n_coils=3, coil_seed=2, b0_hz=sf.b0_harmonics(where, {"x2-y2": 80.0}, radius_mm=100.0),
        b1_scale=(1 - where[0] / 800).to(torch.float32), concomitant=True,
    )  # fmt: skip
    errors = ScannerErrors(
        gradient_delay_us=(2.0, -1.0, 0.0), eddy=((0.01, 0.8),), motion=Motion(shift, turn),
        fat_suppression=0.5,
    )  # fmt: skip
    a, b = both(gradient_lines(N), blob_maps(N), scanner, errors)
    assert relative(b, a) < 2e-5


def test_a_slice_profile_agrees():
    a, b = both(selective(N, 90.0), blob_maps(N), HEAD, ScannerErrors(slice_profile="bloch"))
    assert relative(b, a) < 2e-5


def test_the_volume_with_motion_agrees():
    nz, n = 4, 8
    seq = volume_lines(nz, n, 0.04)
    layers = []
    for i in range(8):
        maps = blob_maps(n, d=(0.002 * i, 0.0))
        maps.slice_mm = 5.0
        layers.append(maps)
    shift = np.tile([2.0, -1.0, 3.0], (nz * n, 1))
    turn = np.tile([4.0, 0.0, 7.0], (nz * n, 1))
    z = torch.linspace(-200, 200, 8)[:, None, None].expand(8, 16, 16).contiguous()
    scanner = dataclasses.replace(HEAD, b0_hz=z, errors=ScannerErrors(motion=Motion(shift, turn)))
    kw = {"matrix": (nz, n, n), "slab_mm": 40.0, "noise_seed": 3}
    a = play_volume(seq, layers, scanner, **kw).signal
    b = play_volume(
        seq, [move(m) for m in layers], dataclasses.replace(scanner, b0_hz=z.cuda()), **kw
    )
    assert relative(b.signal.cpu(), a) < 2e-5


def test_dielectric_maps_agree():
    where = sf.positions((32, 32), (16, 16), (224.0, 224.0))
    a = sf.dielectric_maps(where, 4, field_t=7.0, seed=1)
    b = sf.dielectric_maps(where.cuda(), 4, field_t=7.0, seed=1)
    assert relative(b[0].cpu(), a[0]) < 1e-5 and relative(b[1].cpu(), a[1]) < 1e-5
