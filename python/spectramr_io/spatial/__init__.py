"""Spatial preparation of a volume: resampling onto a grid, registration, skull stripping, and
carrying a scan to a template and an atlas' labels back.

Volumes are ``(X, Y, Z)`` with optional leading batch and channel axes; positions are LPS
millimetres as in SimpleITK. A transform is a ``4x4`` matrix that maps a point of the *fixed* (output) image to the
*moving* (input) image, so :func:`resample_to` takes what :func:`register` returns.
Every function runs on the device of its tensor.
"""

from spectramr_io.spatial.brain import brain_mask
from spectramr_io.spatial.deformable import (
    invert_displacement,
    jacobian,
    match_intensities,
    register_deformable,
)
from spectramr_io.spatial.grid import Grid
from spectramr_io.spatial.labels import fuse_labels, region_statistics, transfer_labels
from spectramr_io.spatial.mask_tools import (
    close_mask,
    fill_holes,
    grow,
    largest_component,
    open_mask,
    shrink,
)
from spectramr_io.spatial.matrices import compose, invert, load_transform, save_transform
from spectramr_io.spatial.normalise import Normalisation, to_template
from spectramr_io.spatial.register import Level, Registration, register
from spectramr_io.spatial.resample import resample_to

__all__ = [
    "Grid",
    "Level",
    "Normalisation",
    "Registration",
    "brain_mask",
    "close_mask",
    "compose",
    "fill_holes",
    "fuse_labels",
    "grow",
    "invert",
    "invert_displacement",
    "jacobian",
    "largest_component",
    "load_transform",
    "match_intensities",
    "open_mask",
    "region_statistics",
    "register",
    "register_deformable",
    "resample_to",
    "save_transform",
    "shrink",
    "to_template",
    "transfer_labels",
]
