"""Write ``grid_sample_golden.npz`` for ``test_grid_sample.py`` from ``torch.nn.functional.grid_sample``.

Run from the repository root: ``python native/tests/goldens/gen_grid_sample_golden.py``. Bilinear,
float32, ``padding_mode`` zeros and border, ``align_corners`` true and false; the grid spans
``[-1.4, 1.4]`` (taps outside the image), with exact edge values and, for zeros, a NaN point; the
``nf*`` cases sample every pair of non-finite and edge coordinates under both paddings.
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
    # 2-D non-finite coordinates, every (x, y) pair of NaN (both signs), ±inf, 1e30, -0 and two
    # finite values, on odd sizes and size-1 axes; own generator, so the arrays above keep their bytes.
    nf = torch.Generator().manual_seed(12)
    neg_nan = float(np.array([0xFFC00000], np.uint32).view(np.float32)[0])
    vals = torch.tensor(
        [float("nan"), neg_nan, float("inf"), float("-inf"), 0.3, -1.7, 1e30, -0.0],
        dtype=torch.float32,
    )
    pairs = torch.cartesian_prod(vals, vals).reshape(1, len(vals), len(vals), 2)
    for shape in ((1, 2, 3, 4), (1, 1, 1, 4), (1, 1, 3, 1), (1, 1, 1, 1)):
        x = torch.randn(shape, generator=nf)
        key = "nf" + "x".join(map(str, shape))
        arrays[f"x__{key}"] = x.numpy()
        arrays[f"grid__{key}"] = arrays[f"gridnan__{key}"] = pairs.numpy()
        for pad in ("zeros", "border"):
            for ac in (False, True):
                y = F.grid_sample(x, pairs, mode="bilinear", padding_mode=pad, align_corners=ac)
                arrays[f"out__{key}__{pad}__{int(ac)}"] = y.numpy()
    np.savez(HERE / "grid_sample_golden.npz", **arrays)


if __name__ == "__main__":
    main()
