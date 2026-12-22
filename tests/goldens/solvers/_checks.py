"""Shared by the builder modules."""

import numpy as np
from scipy.sparse.linalg import lsqr

MASKS = ("uniform_r2", "random_r4")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def damped_lsqr(op, y, mu):
    """``min ||Ax - y||^2 + mu ||x||^2``."""
    return lsqr(op, y.ravel(), damp=np.sqrt(mu), atol=1e-14, btol=1e-14, iter_lim=2000)[0]
