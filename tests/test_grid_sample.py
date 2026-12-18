"""``kernels/interp/grid_sample.rs`` against ``torch.nn.functional.grid_sample`` (bitwise)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _device_parity import canonical_nans

native = pytest.importorskip("spectramr_io")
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
    # Bits, so NaN positions and a zero's sign count; a computed NaN is the canonical one.
    np.testing.assert_array_equal(out.view(np.uint32), canonical_nans(want).view(np.uint32))


def test_unknown_padding_raises():
    x = np.zeros((1, 1, 2, 2), np.float32)
    with pytest.raises(ValueError, match="padding_mode must be one of"):
        native.grid_sample_into(
            x,
            np.zeros((1, 1, 1, 2), np.float32),
            np.empty((1, 1, 1, 1), np.float32),
            padding_mode="reflection",
        )


def test_an_output_overlapping_an_input_raises():
    # rust-numpy's borrow check refuses most overlaps first; the binding's own check backs it.
    buf = np.zeros((1, 1, 4, 4), np.float32)
    grid = np.zeros((1, 4, 4, 2), np.float32)
    with pytest.raises((ValueError, TypeError), match=r"overlap|borrowed"):
        native.grid_sample_into(buf, grid, buf)
    flat = np.zeros(48, np.float32)
    g = flat[:32].reshape(1, 4, 4, 2)
    out = np.frombuffer(flat.data, dtype=np.float32)[16:32].reshape(1, 1, 4, 4)
    with pytest.raises(ValueError, match="overlap"):
        native.grid_sample_into(np.zeros((1, 1, 4, 4), np.float32), g, out)
