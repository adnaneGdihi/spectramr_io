"""Write ``bicubic_golden.npz`` for ``test_bicubic.py``: ``F.interpolate(mode="bicubic")`` on CPU.

Run: ``python native/tests/goldens/gen_bicubic_golden.py``. Up- and downsampling, odd and even
sizes, both ``align_corners``, a NaN and an inf in the input.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
SIZES = {"up": ((3, 4), (17, 22)), "odd": ((5, 7), (40, 33)), "down": ((19, 16), (7, 9)),
         "one": ((1, 6), (4, 13)), "same": ((6, 5), (6, 5))}  # fmt: skip


def main() -> None:
    g = torch.Generator().manual_seed(3)
    arrays = {"meta__torch": np.array(torch.__version__)}
    for key, ((h, w), (ho, wo)) in SIZES.items():
        x = torch.randn(2, 3, h, w, generator=g) * 4
        if key == "odd":
            x[0, 1, 2, 3] = float("nan")
            x[1, 0, 4, 0] = float("inf")
        arrays[f"x__{key}"] = x.numpy()
        for ac in (0, 1):
            out = F.interpolate(x, size=(ho, wo), mode="bicubic", align_corners=bool(ac))
            arrays[f"out__{key}__{ac}"] = out.numpy()
    path = HERE / "bicubic_golden.npz"
    np.savez_compressed(path, **arrays)
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
