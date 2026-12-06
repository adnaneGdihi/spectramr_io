"""Freeze ``pde_synthetic.py``'s Burgers and Darcy generators: the oracle of ``datasets/tests_pde.rs``.

Per case: the owner's noise (``default_rng(seed).standard_normal``, cast to float32 as the owner
does), its random field, the solution, and the owner's own sensitivity floor: the largest change
of the solution when every input value moves one float32 ulp, coherently or in random sign
patterns (no port can match closer than the owner matches itself). ``dist__*`` holds one statistic per item over 64 owner seeds, for the
two-sample KS check of the Rust draws. Run from the repository root while the Python path exists:

    python native/tests/goldens/gen_pde_golden.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from spectramr.data.datasets import pde_synthetic as pde

OUT = Path(__file__).parent / "pde_golden.npz"
BURGERS = [(32, 3), (64, 7), (128, 11)]
DARCY = [(16, 0.2, 1), (32, 0.2, 5), (24, 0.1, 2)]
N_DIST = 64


def floor_of(solve, x: np.ndarray, y: np.ndarray) -> np.float64:
    """Largest change of ``solve(x)`` from ``y`` when every value of ``x`` moves one float32 ulp:
    all up, then five random sign patterns (an ill-conditioned case amplifies a mixed pattern,
    which is what FFT rounding is, far more than a coherent one)."""
    up, down = np.nextafter(x, np.float32(np.inf)), np.nextafter(x, np.float32(-np.inf))
    g = np.random.default_rng(0)
    moved = [up] + [np.where(g.random(x.shape) < 0.5, up, down) for _ in range(5)]
    return np.float64(max(np.abs(solve(m.astype(np.float32)) - y).max() for m in moved))


def main() -> None:
    out: dict[str, np.ndarray] = {}
    for n, seed in BURGERS:
        noise = np.random.default_rng(seed).standard_normal(n).astype(np.float32)
        u0 = pde._grf_1d(n, length_scale=0.05, seed=seed)
        ut = pde._burgers_solve(u0)
        floor = floor_of(pde._burgers_solve, u0, ut)
        out |= {
            f"burgers__{n}__noise": noise,
            f"burgers__{n}__u0": u0,
            f"burgers__{n}__ut": ut,
            f"burgers__{n}__floor": np.float64(floor),
        }
    for n, scale, seed in DARCY:
        noise = np.random.default_rng(seed).standard_normal((n, n)).astype(np.float32)
        a = pde._grf_2d(n, length_scale=scale, seed=seed)
        u = pde._darcy_solve(a)
        floor = floor_of(pde._darcy_solve, a, u)
        out |= {
            f"darcy__{n}__noise": noise,
            f"darcy__{n}__a": a,
            f"darcy__{n}__u": u,
            f"darcy__{n}__floor": np.float64(floor),
            f"darcy__{n}__scale": np.float64(scale),
        }
    burgers, darcy = pde.BurgersDataset(resolution=64), pde.DarcyDataset(resolution=16)
    out["dist__burgers64_max"] = np.array(
        [float(burgers[i]["target"].data.abs().max()) for i in range(N_DIST)]
    )
    out["dist__darcy16_max"] = np.array(
        [float(darcy[i]["target"].data.max()) for i in range(N_DIST)]
    )
    out["meta__versions"] = np.array(f"numpy {np.__version__}")
    np.savez_compressed(OUT, **out)
    print(OUT, len(out))


if __name__ == "__main__":
    main()
