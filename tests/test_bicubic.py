"""``kernels/interp/bicubic.rs`` against ``F.interpolate(mode="bicubic")`` on CPU (bitwise).

The bitwise claim holds for a torch build whose ``UpSampleKernel.cpp`` runs its AVX2 code with
FMA contraction (the x86-64 wheels); see the module doc.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")
Z = np.load(Path(__file__).parent / "goldens" / "bicubic_golden.npz")
CASES = sorted(k.split("__", 1)[1] for k in Z.files if k.startswith("out__"))


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("case", CASES)
def test_bitwise_against_torch(case, threads):
    key, ac = case.split("__")
    want = Z[f"out__{case}"]
    out = np.empty_like(want)
    native.interpolate_bicubic_into(
        Z[f"x__{key}"], out, align_corners=bool(int(ac)), threads=threads
    )
    np.testing.assert_array_equal(out, want)


def test_wrong_shapes_raise():
    with pytest.raises(ValueError, match="interpolate_bicubic_into wants"):
        native.interpolate_bicubic_into(
            np.zeros((1, 2, 3, 3), np.float32), np.empty((1, 1, 4, 4), np.float32)
        )
