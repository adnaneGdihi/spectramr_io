"""Analysis of functional series: head motion, slice timing, smoothing, the first-level and group
models, a permutation test and quality measures.

A series is a floating-point tensor ``(..., T)`` with time on the last axis, as NIfTI stores it.
Every function runs on the device of its tensor. Research calculations, not a clinical tool.
"""

from spectramr_io.fmri.design import Design, design_matrix
from spectramr_io.fmri.glm import Contrast, FContrast, GLMFit, fit_glm
from spectramr_io.fmri.group import GroupFit, fit_group
from spectramr_io.fmri.motion import MotionCorrection, correct_motion, motion_parameters
from spectramr_io.fmri.permutation import SignFlipTest, sign_flip_test
from spectramr_io.fmri.quality import (
    dvars,
    framewise_displacement,
    percent_signal_change,
    seed_correlation,
    tsnr,
)
from spectramr_io.fmri.slice_timing import correct_slice_timing, slice_times_from_header
from spectramr_io.fmri.smoothing import smooth
from spectramr_io.fmri.thresholds import (
    Threshold,
    bonferroni_threshold,
    f_to_p,
    fdr_threshold,
    t_to_p,
)

__all__ = [
    "Contrast",
    "Design",
    "FContrast",
    "GLMFit",
    "GroupFit",
    "MotionCorrection",
    "SignFlipTest",
    "Threshold",
    "bonferroni_threshold",
    "correct_motion",
    "correct_slice_timing",
    "design_matrix",
    "dvars",
    "f_to_p",
    "fdr_threshold",
    "fit_glm",
    "fit_group",
    "framewise_displacement",
    "motion_parameters",
    "percent_signal_change",
    "seed_correlation",
    "sign_flip_test",
    "slice_times_from_header",
    "smooth",
    "t_to_p",
    "tsnr",
]
