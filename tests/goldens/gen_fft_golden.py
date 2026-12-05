"""Write the FFT goldens the native kernels are tested against (``test_fft.py``).

Run from the repository root: ``PYTHONPATH=src python native/tests/goldens/gen_fft_golden.py``.

- ``fft_golden_c64.npz``: the owner itself (``fft2c``/``ifft2c``, ``fftnc``/``ifftnc``,
  ``fft1c``/``ifft1c`` from ``infrastructure/physics/fft_ops.py``) on CPU torch, complex64.
- ``fft_golden_c128.npz``: the owner always casts to complex64, so complex128 is the same
  ``ifftshift -> fft(norm="ortho") -> fftshift`` sequence in float64 torch; the script asserts it
  rounds to the owner's complex64 result.
- ``fft_golden_torchio.npz``: upstream ``torchio.transforms.fourier.FourierTransform`` per 3-D
  channel, complex64 and complex128.

Each case ``i`` stores ``{i}_x``, ``{i}_fwd``, ``{i}_inv`` (both directions applied to ``x``) and
``{i}_axes``. Every file stays under the 500 KB pre-commit limit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spectramr.data.volumes.fourier import FourierTransform as RepoFourier
from spectramr.infrastructure.physics.fft_ops import fft1c, fft2c, fftnc, ifft1c, ifft2c, ifftnc
from torchio.transforms.fourier import FourierTransform

HERE = Path(__file__).parent
RNG = np.random.default_rng(20261204)

# (shape, axes): the owner op is chosen from the axes (last two, last three, or one axis).
CENTRED = [
    ((1, 1), (-2, -1)),
    ((2, 3), (-2, -1)),
    ((3, 16), (-2, -1)),
    ((16, 17), (-2, -1)),
    ((17, 31), (-2, -1)),
    ((31, 97), (-2, -1)),
    ((64, 64), (-2, -1)),
    ((2, 4, 16, 17), (-2, -1)),
    ((3, 2, 9, 16), (-2, -1)),
    ((8, 9, 10), (-3, -2, -1)),
    ((2, 1, 8, 9, 10), (-3, -2, -1)),
    ((97,), (-1,)),
    ((5, 33, 7), (1,)),
    ((16, 3), (0,)),
]
C128_MAX = 2500  # complex128 cases are capped by size to fit the file limit
TORCHIO = [(8, 9, 10), (7, 5, 6), (16, 17, 4), (1, 3, 2), (2, 1, 1)]


def _noise(shape: tuple[int, ...], dtype: type) -> np.ndarray:
    return (RNG.standard_normal(shape) + 1j * RNG.standard_normal(shape)).astype(dtype)


def _owner(x: torch.Tensor, axes: tuple[int, ...], inverse: bool) -> torch.Tensor:
    if axes == (-2, -1):
        return (ifft2c if inverse else fft2c)(x)
    if axes == (-3, -2, -1):
        return (ifftnc if inverse else fftnc)(x, dims=axes)
    return (ifft1c if inverse else fft1c)(x, dim=axes[0])


def _sequence64(x: torch.Tensor, axes: tuple[int, ...], inverse: bool) -> torch.Tensor:
    z = torch.fft.ifftshift(x, dim=axes)
    z = (torch.fft.ifftn if inverse else torch.fft.fftn)(z, dim=axes, norm="ortho")
    return torch.fft.fftshift(z, dim=axes)


def _save(name: str, arrays: dict[str, np.ndarray]) -> None:
    path = HERE / name
    np.savez(path, **arrays)
    size = path.stat().st_size
    assert size < 500_000, f"{name} is {size} bytes, over the 500 KB pre-commit limit"
    print(f"{name}: {len(arrays) // 4} cases, {size} bytes")


def centred() -> None:
    c64: dict[str, np.ndarray] = {}
    c128: dict[str, np.ndarray] = {}
    for i, (shape, axes) in enumerate(CENTRED):
        x64 = _noise(shape, np.complex64)
        x128 = _noise(shape, np.complex128)
        t64, t128 = torch.from_numpy(x64), torch.from_numpy(x128)
        c64 |= {
            f"{i}_x": x64,
            f"{i}_fwd": _owner(t64, axes, False).numpy(),
            f"{i}_inv": _owner(t64, axes, True).numpy(),
            f"{i}_axes": np.array(axes),
        }
        fwd, inv = _sequence64(t128, axes, False), _sequence64(t128, axes, True)
        for got, inverse in ((fwd, False), (inv, True)):
            owner = _owner(t128, axes, inverse)
            assert owner.dtype == torch.complex64
            torch.testing.assert_close(got.to(torch.complex64), owner, rtol=1e-5, atol=1e-5)
        if np.prod(shape) <= C128_MAX:
            c128 |= {
                f"{i}_x": x128,
                f"{i}_fwd": fwd.numpy(),
                f"{i}_inv": inv.numpy(),
                f"{i}_axes": np.array(axes),
            }
    _save("fft_golden_c64.npz", c64)
    _save("fft_golden_c128.npz", c128)


def torchio_cases() -> None:
    out: dict[str, np.ndarray] = {}
    for i, shape in enumerate(TORCHIO):
        dtype = np.complex64 if i % 2 == 0 else np.complex128
        x = _noise(shape, dtype)
        t = torch.from_numpy(x)
        fwd = FourierTransform.fourier_transform(t)
        inv = FourierTransform.inv_fourier_transform(t)
        assert fwd.dtype == t.dtype and inv.dtype == t.dtype
        out |= {
            f"{i}_x": x,
            f"{i}_fwd": fwd.numpy(),
            f"{i}_inv": inv.numpy(),
            f"{i}_axes": np.array((-3, -2, -1)),
        }
        # The relation spike.py relies on: torchio = sqrt(N) * fftnc * conj(ramp).
        repo = RepoFourier.fourier_transform(t.to(torch.complex64)).to(t.dtype)
        ramp = RepoFourier.torchio_ramp(shape).to(t.dtype)
        rebuilt = repo * ramp.conj() * float(np.sqrt(np.prod(shape)))
        torch.testing.assert_close(rebuilt, fwd, rtol=1e-4, atol=1e-4)
    _save("fft_golden_torchio.npz", out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    centred()
    torchio_cases()
