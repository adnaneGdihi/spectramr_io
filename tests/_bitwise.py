"""Bit-for-bit comparison of a float32 array against an oracle, shared by the surface tests."""

import numpy as np


def same_f32(got, want):
    assert got.dtype == np.float32 and got.shape == want.shape
    assert np.array_equal(got.view(np.uint32), np.ascontiguousarray(want).view(np.uint32))
