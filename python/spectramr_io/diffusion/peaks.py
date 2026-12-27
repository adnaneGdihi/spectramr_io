"""The directions of the maxima of a fibre orientation distribution."""

from __future__ import annotations

import math
from typing import Any

from spectramr_io.diffusion.sphere import degree_of, harmonics, hemisphere
from spectramr_io.dispatch import exact_products

PEAKS = "diffusion:peaks"
#: Directions searched (about 3.7 degrees apart) and the neighbours a maximum must reach.
DIRECTIONS, NEIGHBOURS = 1500, 24


def peaks(fod: Any, *, count: int = 3, relative: float = 0.1, separation: float = 25.0) -> Any:
    """The ``count`` largest maxima of harmonic coefficients ``(n, *spatial)``, ``(count, 3,
    *spatial)``: unit direction times amplitude, zeros where there are fewer. A maximum is kept
    above ``relative`` of the voxel's largest and ``separation`` degrees from a larger one."""
    from spectramr_io import dispatch

    return dispatch.op(
        PEAKS, fod, count=int(count), relative=float(relative), separation=float(separation)
    )


def peaks_run(
    fod: Any, *, count: int, relative: float, separation: float,
    frame: tuple[int, int] | None = None,
) -> Any:  # fmt: skip
    """The entry of ``diffusion:peaks`` on both backends."""
    import torch

    n = fod.shape[0]
    lmax = degree_of(n)
    if lmax is None:
        raise ValueError(f"peaks: {n} coefficients are no even harmonic basis")
    if count < 1 or not 0 <= relative < 1 or not 0 <= separation < 90:
        raise ValueError("peaks: needs count >= 1, 0 <= relative < 1 and 0 <= separation < 90")
    spatial = tuple(fod.shape[1:])
    f = fod.reshape(n, -1).T.float()
    dirs = torch.as_tensor(hemisphere(DIRECTIONS), dtype=torch.float32, device=fod.device)
    basis = harmonics(dirs, lmax).float()
    with exact_products(f):
        near = (dirs @ dirs.T).abs().topk(NEIGHBOURS + 1).indices
        out = torch.zeros(len(f), count, 3, device=fod.device)
        for start in range(0, len(f), 8192):
            amp = torch.nan_to_num(f[start : start + 8192] @ basis.T)
            maximum = amp >= amp[:, near].amax(-1)
            floor = relative * amp.amax(1, keepdim=True)
            left = torch.where(maximum & (amp > floor) & (amp > 0), amp, 0.0)
            for k in range(count):
                value, at = left.max(1)
                chosen = dirs[at]
                out[start : start + 8192, k] = chosen * value[:, None]
                close = (chosen @ dirs.T).abs() >= math.cos(math.radians(separation))
                left = torch.where(close, 0.0, left)
    return out.movedim(0, -1).reshape(count, 3, *spatial)
