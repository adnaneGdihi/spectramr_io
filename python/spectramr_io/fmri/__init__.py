"""Analysis of functional series: slice timing, the first-level GLM and quality measures.

A series is a floating-point tensor ``(..., T)`` with time on the last axis, as NIfTI stores it.
Every function runs on the device of its tensor. Research calculations, not a clinical tool.
"""

from spectramr_io.fmri.design import Design, design_matrix
from spectramr_io.fmri.glm import Contrast, GLMFit, fit_glm
from spectramr_io.fmri.quality import (
    dvars,
    framewise_displacement,
    percent_signal_change,
    seed_correlation,
    tsnr,
)
from spectramr_io.fmri.slice_timing import correct_slice_timing, slice_times_from_header
from spectramr_io.fmri.thresholds import Threshold, bonferroni_threshold, fdr_threshold, t_to_p

__all__ = [
    "Contrast",
    "Design",
    "GLMFit",
    "Threshold",
    "bonferroni_threshold",
    "correct_slice_timing",
    "design_matrix",
    "dvars",
    "fdr_threshold",
    "fit_glm",
    "framewise_displacement",
    "percent_signal_change",
    "seed_correlation",
    "slice_times_from_header",
    "t_to_p",
    "tsnr",
]
