"""Write ``grid_sample_golden.npz`` for ``test_grid_sample.py`` from ``torch.nn.functional.grid_sample``.

Run from the repository root: ``python native/tests/goldens/gen_grid_sample_golden.py``. Bilinear,
float32, ``padding_mode`` zeros and border, ``align_corners`` true and false; the grid spans
``[-1.4, 1.4]`` (taps outside the image), with exact edge values and, for zeros, a NaN point.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).parent


def main() -> None:
    g = torch.Generator().manual_seed(11)
    arrays: dict[str, np.ndarray] = {"meta__torch": np.array(torch.__version__)}
    for shape, out in (((2, 3, 7, 6), (9, 5)), ((1, 2, 16, 13), (16, 13))):
        x = torch.randn(shape, generator=g)
        grid = (torch.rand((shape[0], *out, 2), generator=g) * 2.8 - 1.4).contiguous()
        grid[0, 0, 0] = torch.tensor([1.0, -1.0])
        grid[0, 0, 1] = torch.tensor([-1.0, 1.0])
        key = "x".join(map(str, shape))
        arrays[f"x__{key}"] = x.numpy()
        arrays[f"grid__{key}"] = grid.numpy()
        for pad in ("zeros", "border"):
            for ac in (False, True):
                gg = grid.clone()
                if pad == "zeros":
                    gg[0, 0, 2, 0] = float("nan")
                    arrays[f"gridnan__{key}"] = gg.numpy()
                y = F.grid_sample(x, gg, mode="bilinear", padding_mode=pad, align_corners=ac)
                arrays[f"out__{key}__{pad}__{int(ac)}"] = y.numpy()
    # 3-D (trilinear, torch's scalar kernel): a small volume, and the D = 1 slab a slice becomes.
    for shape, out in (((1, 2, 3, 5, 4), (2, 4, 3)), ((2, 1, 1, 6, 5), (1, 6, 5))):
        x = torch.randn(shape, generator=g)
        grid = (torch.rand((shape[0], *out, 3), generator=g) * 2.8 - 1.4).contiguous()
        if shape[2] == 1:
            grid[..., 2] = 0.0
        key = "x".join(map(str, shape))
        arrays[f"x__{key}"] = x.numpy()
        arrays[f"grid__{key}"] = grid.numpy()
        arrays[f"gridnan__{key}"] = grid.numpy()
        for pad in ("zeros", "border"):
            for ac in (False, True):
                y = F.grid_sample(x, grid, mode="bilinear", padding_mode=pad, align_corners=ac)
                arrays[f"out__{key}__{pad}__{int(ac)}"] = y.numpy()
    np.savez(HERE / "grid_sample_golden.npz", **arrays)


if __name__ == "__main__":
    main()
