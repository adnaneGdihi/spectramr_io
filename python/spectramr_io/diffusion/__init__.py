"""Diffusion beyond the tensor: kurtosis, constrained spherical deconvolution and its peaks. Every
function runs on the device of its series."""

from spectramr_io.diffusion.csd import csd, fibre_response
from spectramr_io.diffusion.kurtosis import kurtosis
from spectramr_io.diffusion.peaks import peaks

__all__ = ["csd", "fibre_response", "kurtosis", "peaks"]
