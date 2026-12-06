"""``kernels/interp/grid_sample.rs`` against ``torch.nn.functional.grid_sample`` (bitwise)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")
Z = np.load(Path(__file__).parent / "goldens" / "grid_sample_golden.npz")
CASES = sorted(k.split("__", 1)[1] for k in Z.files if k.startswith("out__"))


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("case", CASES)
def test_bitwise_against_torch(case, threads):
    key, pad, ac = case.split("__")
    x = Z[f"x__{key}"]
    grid = Z[f"gridnan__{key}"] if pad == "zeros" else Z[f"grid__{key}"]
    want = Z[f"out__{case}"]
    out = np.empty_like(want)
    native.grid_sample_into(
        x, grid, out, padding_mode=pad, align_corners=bool(int(ac)), threads=threads
    )
    np.testing.assert_array_equal(out, want)


def test_unknown_padding_raises():
    x = np.zeros((1, 1, 2, 2), np.float32)
    with pytest.raises(ValueError, match="padding_mode must be one of"):
        native.grid_sample_into(
            x,
            np.zeros((1, 1, 1, 2), np.float32),
            np.empty((1, 1, 1, 1), np.float32),
            padding_mode="reflection",
        )
