"""Write the Gaussian-blur goldens the native kernels are tested against (``test_conv.py``).

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_conv_golden.py``.

``conv_golden.npz``, one case ``i`` per call of the owner ``data/volumes/noise.py::blur``
(``ndi.gaussian_filter(channel, std_mm / spacing)``, reflect, truncate 4):
``{i}_x`` (one 3-D channel), ``{i}_spacing``, ``{i}_std`` (mm), ``{i}_out`` (the owner's result),
and ``{i}_w{a}``, the weights scipy applies along axis ``a`` (``_gaussian_kernel1d(...)[::-1]``,
NumPy's ``exp``) so the convolution itself can be checked bitwise with the weights injected.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.ndimage._filters import _gaussian_kernel1d
from spectramr.data.volumes.noise import blur

HERE = Path(__file__).parent
RNG = np.random.default_rng(20261206)

CASES = [  # (shape, dtype, spacing, std in mm)
    ((9, 12, 7), np.float32, (1.0, 1.0, 1.0), (1.5, 0.7, 2.2)),
    ((6, 5, 1), np.float32, (0.9, 1.1, 3.0), (1.0, 2.0, 1.5)),  # depth 1, radius > length
    ((16, 16, 10), np.float32, (0.5, 0.5, 2.0), (0.0, 1.2, 0.3)),  # a skipped axis
    ((4, 20, 6), np.float32, (1.0, 1.0, 1.0), (3.0, 0.5, 2.0)),  # radius 12 on 4 voxels
    ((8, 9, 10), np.float64, (1.0, 0.8, 1.2), (1.1, 1.7, 0.9)),
    ((12, 13, 9), np.float32, (1.0, 1.0, 1.0), (0.2, 0.05, 1e-16)),  # tiny and sub-threshold
]


def main() -> None:
    payload: dict[str, np.ndarray] = {}
    for i, (shape, dtype, spacing, std) in enumerate(CASES):
        x = (RNG.standard_normal(shape) * 10 + 50).astype(dtype)
        out = blur(torch.from_numpy(x), spacing, std).numpy()
        assert out.dtype == dtype
        payload |= {
            f"{i}_x": x,
            f"{i}_spacing": np.asarray(spacing),
            f"{i}_std": np.asarray(std),
            f"{i}_out": out,
        }
        for a, sd in enumerate(np.asarray(std) / np.asarray(spacing)):
            sd = float(sd)
            payload[f"{i}_w{a}"] = (
                _gaussian_kernel1d(sd, 0, int(4.0 * sd + 0.5))[::-1].copy()
                if sd > 1e-15
                else np.zeros(0)
            )
    np.savez_compressed(HERE / "conv_golden.npz", **payload)
    print(f"wrote {len(CASES)} cases, scipy {scipy.__version__}, numpy {np.__version__}")


if __name__ == "__main__":
    main()
