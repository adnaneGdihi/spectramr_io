"""Subjects and instances for the MRI layout stages (``spectramr_io.subjects.mri``), by public name.

``CASES`` maps a class to ``(make, subject, bound)``: ``bound`` is the largest host/CUDA difference
as a part of the image's peak, 0 for bitwise.
"""

from __future__ import annotations

import numpy as np
import spectramr_io as sio
import torch
from _device_parity import assert_bitwise, assert_close

AFFINE = np.diag([1.0, 1.5, 2.0, 1.0])
SHAPE = (1, 8, 8, 6)


def image(shape=SHAPE, affine=AFFINE, seed=0, dtype=torch.float32, kind=None):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(shape, generator=g, dtype=torch.float64) + 0.05
    if dtype.is_complex:
        x = torch.complex(x, x.flip(1))
    return (kind or sio.ScalarImage)(tensor=x.to(dtype), affine=affine)


def pair(shape=SHAPE, **fields):
    """``input`` and ``target`` on one grid, with the entry the keyed draws read."""
    return sio.Subject(
        input=image(shape), target=image(shape, seed=1), **{"file_id": "f", **fields}
    )


def kspace():
    return sio.Subject(
        input=image(), kspace=image((1, 8, 8, 2), dtype=torch.complex64), file_id="f"
    )


def scoped(transform, subject, *, pass_index=0, seed=5):
    with sio.draw_scope("x", pass_index=pass_index, seed=seed):
        return transform(subject)


def by_shape(reference, name, grids):
    """A rule for ``_ResampleToReferenceTransform``: another shape is another grid."""
    return "keep" if grids[reference][0] == grids[name][0] else "resample"


def same_values(got, want, bound, what):
    assert (got.shape, got.dtype) == (want.shape, want.dtype), what
    if bound:
        assert_close(got, want, bound, what)
    else:
        assert_bitwise(got, want, what)


CASES = {
    "SlabToChannel": (sio.SlabToChannel, pair, 0.0),
    "SelectMiddleSlice": (sio.SelectMiddleSlice, pair, 0.0),
    "EnsureSpatialConsistency": (sio.EnsureSpatialConsistency, pair, 0.0),
    "SmartGeometricStandardization": (
        lambda: sio.SmartGeometricStandardization((12, 20)), pair, 2e-5),
    "_EnsureMinimumSpatialSize": (lambda: sio._EnsureMinimumSpatialSize((9, 5, 9)), pair, 0.0),
    "GraphEncodingTransform": (
        lambda: sio.GraphEncodingTransform(4, 20, run_seed=3), kspace, 2e-5),
    "JointKSpaceImageRotation": (
        lambda: sio.JointKSpaceImageRotation(group="SE2", run_seed=3), pair, 2e-5),
    "SliceProfileTransform": (
        lambda: sio.SliceProfileTransform(slice_thickness_mm=4.0), pair, 2e-5),
    "ResolutionDegradation": (
        lambda: sio.ResolutionDegradation([0.5, 0.75], [4.0], run_seed=3), pair, 2e-5),
}  # fmt: skip


def same(got, want, bound=0.0):
    """Two subjects hold the same entries; image and tensor values within ``bound`` of the peak."""
    assert set(got) == set(want)
    for key, w in want.items():
        g = got[key]
        if isinstance(w, sio.Image):
            assert type(g) is type(w) and np.array_equal(g.affine, w.affine), key
            g, w = g.data, w.data
        if not torch.is_tensor(w):
            assert g == w, key
            continue
        same_values(g, w, bound, key)
