"""Write ``shift_golden.npz`` for ``test_shift.py`` from the Python owners of the two shifts.

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_shift_golden.py``.
``fourier_shift`` (``infrastructure/physics/subpixel_registration.py``) on complex64 and
complex128 image planes, even and odd sizes, one shift per plane (integer, fractional, zero,
negative); ``shift_kspace`` (``data/datasets/m4raw_registration.py``) on centred k-space.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.data.datasets.m4raw_registration import shift_kspace
from spectramr.infrastructure.physics.subpixel_registration import fourier_shift

HERE = Path(__file__).parent
G = torch.Generator().manual_seed(5)
OUT: dict[str, np.ndarray] = {}


def cplx(*shape, dtype=torch.complex64):
    real = torch.float32 if dtype == torch.complex64 else torch.float64
    return torch.complex(
        torch.randn(*shape, generator=G, dtype=real), torch.randn(*shape, generator=G, dtype=real)
    )


SHIFTS = [[(0.37, -1.25), (2.0, 0.0), (0.0, 0.0)], [(-0.5, 0.5), (1.0, 3.0), (-2.75, 0.125)]]
for name, (h, w), dtype in [
    ("c64_even", (16, 12), torch.complex64),
    ("c64_odd", (9, 7), torch.complex64),
    ("c128_even", (16, 12), torch.complex128),
]:
    x = cplx(2, 3, h, w, dtype=dtype)
    shifts = torch.tensor(SHIFTS, dtype=torch.float32)
    OUT[f"fs_in_{name}"] = x.numpy()
    OUT[f"fs_shift_{name}"] = shifts.numpy()
    OUT[f"fs_out_{name}"] = fourier_shift(x, shifts).numpy()

for name, (h, w), dtype, (dy, dx) in [
    ("c64", (10, 8), torch.complex64, (0.37, -1.2)),
    ("c64_odd", (9, 7), torch.complex64, (-2.5, 0.75)),
    ("c64_zero", (10, 8), torch.complex64, (0.0, 0.0)),
    ("c128", (10, 8), torch.complex128, (1.1, 0.0)),
]:
    k = cplx(2, 3, h, w, dtype=dtype)
    OUT[f"sk_in_{name}"] = k.numpy()
    OUT[f"sk_shift_{name}"] = np.array([dy, dx], np.float64)
    OUT[f"sk_out_{name}"] = shift_kspace(k, dy, dx).numpy()

OUT["meta__versions"] = np.array(f"torch {torch.__version__}, numpy {np.__version__}")
np.savez_compressed(HERE / "shift_golden.npz", **OUT)
