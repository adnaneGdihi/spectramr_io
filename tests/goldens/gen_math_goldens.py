"""Write the torch CPU outputs the native elementwise and reduction kernels are held to.

No Python owner is involved beyond torch: the intensity transforms call these torch ops, and
the RSS owner is ``torch.sqrt(torch.sum(torch.abs(x) ** 2, dim=0, keepdim=True))``. Run with
any tree on the path (torch 2.13 here)::

    python <plane>/native/tests/goldens/gen_math_goldens.py

Inputs are not stored: :func:`inputs` rebuilds them from an integer LCG with exact float ops, so
``test_math.py`` regenerates them bit for bit. ``math_ops.npz`` holds the outputs (< 500 KB).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
SPECIALS = [np.nan, np.inf, -np.inf, 0.0, -0.0, 1e-40, -1e-40, 1.0, -1.0, 88.0, -104.0, 1e30]
UNARY = {
    "abs": torch.abs,
    "sqrt": torch.sqrt,
    "sign": torch.sign,
    "exp": torch.exp,
    "log1p": torch.log1p,
    "expm1": torch.expm1,
    "scale_offset/1.37/-0.21": lambda x: x * 1.37 + -0.21,
    "clamp/-1.0/0.5": lambda x: torch.clamp(x, -1.0, 0.5),
    "clamp/None/0.5": lambda x: torch.clamp(x, max=0.5),
    "nan_to_num": torch.nan_to_num,
    "nan_to_num/1.5/7.0/-7.0": lambda x: torch.nan_to_num(x, 1.5, 7.0, -7.0),
}
UNARY.update(
    {f"pow/{p}": (lambda x, p=p: torch.pow(x, p)) for p in (2.0, 3.0, -0.5, -1.0, -2.0, 0.5, 0.7)}
)
POW10 = np.array([float(f"1e{k}") for k in range(-5, 5)])  # decimal parsing, not np.power
SIZES = (1, 2, 7, 4095, 4096, 4097, 100_003, 1_000_003)
UNARY_N = {"float32": 2048, "float64": 1024}


def lcg(n: int, salt: int) -> np.ndarray:
    """``n`` uniforms in [0, 1) from 53 LCG bits: integer arithmetic, identical everywhere."""
    i = np.arange(n, dtype=np.uint64) + np.uint64(salt * 7919)
    s = i * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
    s ^= s >> np.uint64(29)
    s *= np.uint64(0xBF58476D1CE4E5B9)
    s ^= s >> np.uint64(32)
    return (s >> np.uint64(11)).astype(np.float64) * 2.0**-53


def inputs(n: int, dtype: str, salt: int = 0) -> np.ndarray:
    """Values spanning ten decades with both signs; the first entries are the IEEE specials."""
    u, v = lcg(n, salt), lcg(n, salt + 1)
    # np.power on AVX-512 (SVML) is off by 1 ulp at 10**-5; parsed literals are correctly rounded everywhere.
    x = (u - 0.4) * POW10[np.floor(v * 10 - 5).astype(np.int64) + 5]
    if n >= len(SPECIALS):
        x[: len(SPECIALS)] = SPECIALS
    return x.astype(dtype)


def reduction_input(n: int, dtype: str) -> np.ndarray:
    """``n`` finite values (the specials skipped), so sums and spreads are informative."""
    return np.ascontiguousarray(inputs(n + 16, dtype, salt=3)[16:])


def complex_inputs(shape: tuple[int, ...], dtype: str) -> np.ndarray:
    n = int(np.prod(shape))
    re, im = (lcg(n, 5) - 0.5) * 8, (lcg(n, 6) - 0.5) * 8
    return (re + 1j * im).astype(dtype).reshape(shape)


def main() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for dt in ("float32", "float64"):
        x = torch.from_numpy(inputs(UNARY_N[dt], dt))
        for name, f in UNARY.items():
            out[f"unary/{dt}/{name}"] = f(x).numpy()
        for n in SIZES:
            r = torch.from_numpy(reduction_input(n, dt))
            out[f"reduce/{dt}/{n}"] = np.array([
                r.sum().item(), r.mean().item(), r.std().item(), r.std(correction=0).item(),
                r.min().item(), r.max().item(),
            ])  # fmt: skip
            out[f"reduce/{dt}/{n}/exact"] = np.array([math.fsum(r.numpy().astype(np.float64))])
    for dt in ("complex64", "complex128"):
        z = torch.from_numpy(complex_inputs((2048,), dt))
        out[f"cabs/{dt}"] = torch.abs(z).numpy()
        c = torch.from_numpy(complex_inputs((8, 24, 32), dt))
        out[f"rss/{dt}"] = torch.sqrt(torch.sum(torch.abs(c) ** 2, dim=0, keepdim=True)).numpy()
        c37 = torch.from_numpy(complex_inputs((37, 8, 16), dt))  # past torch's 16-row groups
        out[f"rss37/{dt}"] = torch.sqrt(torch.sum(torch.abs(c37) ** 2, dim=0, keepdim=True)).numpy()
    real = torch.from_numpy(inputs(8 * 24 * 32, "float32", salt=9).reshape(8, 24, 32))
    out["rss/float32"] = torch.sqrt(torch.sum(torch.abs(real) ** 2, dim=0, keepdim=True)).numpy()
    return out


if __name__ == "__main__":
    np.savez_compressed(HERE / "math_ops.npz", **main())
    size = (HERE / "math_ops.npz").stat().st_size
    assert size < 500_000, f"math_ops.npz is {size} bytes"
    print("math_ops.npz", size, "torch", torch.__version__)
