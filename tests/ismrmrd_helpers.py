"""The ISMRMRD selection oracle and fixtures for the native reader tests.

The files are written by `spectramr_io.testing.ismrmrd`; this module holds what a reader must
return for them, computed independently of the reader.
"""

import numpy as np
from spectramr_io.testing.ismrmrd import CAL, CAL_IMG, NS, acquisitions, write

EXCLUDED = (19, 20, 23, 24, 26, 27, 28, 29, 30, 31)


def expected(heads, data, traj, include=()):
    """The standard's selection, computed independently of the reader."""
    flags = heads["flags"].astype(np.uint64)
    excl = np.uint64(sum(1 << (f - 1) for f in EXCLUDED if f not in include))
    hit = flags & excl
    cal_img = (flags & np.uint64(1 << (CAL_IMG - 1))) != 0
    hit = np.where(cal_img, hit & ~np.uint64(1 << (CAL - 1)), hit)
    keep = np.flatnonzero(hit == 0)
    crop = [slice(int(heads["discard_pre"][i]), NS - int(heads["discard_post"][i])) for i in keep]
    k = np.stack([data[i][:, s] for i, s in zip(keep, crop, strict=True)])
    t = np.stack([traj[i][s] for i, s in zip(keep, crop, strict=True)])
    return keep, k, t


def mixed_file(tmp_path):
    acq = acquisitions()
    return write(tmp_path / "mixed.h5", *acq), acq


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def oracle_keeps(a):
    """The imaging rule through ismrmrd-python's own flag test."""
    if any(a.is_flag_set(f) for f in EXCLUDED if f != CAL):
        return False
    return not a.is_flag_set(CAL) or a.is_flag_set(CAL_IMG)
