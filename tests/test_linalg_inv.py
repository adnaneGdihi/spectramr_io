"""``linalg_inv_batch`` (kernels/linalg/inv.rs) against ``torch.linalg.inv`` in complex128.

Both are float64 LU-style solves, so they differ by a few ulps times the condition number:
the bound is ``64 n eps cond(A) max|A^-1|`` per matrix. A singular input raises on both sides,
and the batch is the same bytes at any thread count.
"""

from __future__ import annotations

import numpy as np
import pytest

native = pytest.importorskip("spectramr_native")
torch = pytest.importorskip("torch")
EPS = np.finfo(np.float64).eps


def inv(a, threads=None):
    out = np.empty_like(a)
    native.linalg_inv_batch(a, out, threads=threads)
    return out


def random(n, count, seed):
    r = np.random.default_rng(seed)
    return (r.normal(size=(count, n, n)) + 1j * r.normal(size=(count, n, n))).astype(np.complex128)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 16])
def test_the_inverse_is_torchs_to_the_conditioned_bound(n):
    a = random(n, 300, n)
    got = inv(a)
    want = torch.linalg.inv(torch.from_numpy(a)).numpy()
    cond = np.linalg.cond(a)
    err = np.abs(got - want).max(axis=(1, 2))
    bound = 64 * n * EPS * cond * np.abs(want).max(axis=(1, 2))
    assert (err <= bound).all(), (err / bound).max()


def test_a_row_swap_matrix_and_a_loaded_near_singular_one():
    a = np.array([[[0, 2], [1j, 0]], [[2, 2], [2, 2 + 2e-6]]], np.complex128)
    got = inv(a)
    want = torch.linalg.inv(torch.from_numpy(a)).numpy()
    assert np.allclose(got, want, rtol=1e-8, atol=0)


def test_a_singular_matrix_raises():
    with pytest.raises(ValueError, match="singular"):
        inv(np.array([[[1, 2], [2, 4]]], np.complex128))


def test_shapes_are_checked_and_threads_do_not_change_the_bytes():
    with pytest.raises(ValueError, match="n, n"):
        inv(np.zeros((2, 3, 4), np.complex128))
    with pytest.raises(ValueError, match="shape of a"):
        native.linalg_inv_batch(random(3, 2, 0), np.empty((3, 3, 3), np.complex128))
    big = random(4, 50_000, 1)
    assert inv(big, 1).tobytes() == inv(big, 5).tobytes()
