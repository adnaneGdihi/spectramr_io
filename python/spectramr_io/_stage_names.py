"""The MRI stages ``spectramr_io.<name>`` serves, by module under :mod:`spectramr_io.subjects.mri`.

Apart from that package so that ``import spectramr_io`` reads the names without importing torch.
"""

from __future__ import annotations

STAGES: dict[str, tuple[str, ...]] = {
    "brain_extraction": ("BrainExtraction",),
    "canonical_orientation": ("CanonicalOrientation",),
    "deface": ("Deface",),
    "diffusion_motion": ("DiffusionMotionCorrection",),
    "gibbs_unringing": ("GibbsUnringing",),
    "n4_bias_field": ("N4BiasFieldCorrection",),
    "normalise_to_template": ("NormaliseToTemplate",),
    "register_to_reference": ("RegisterToReference",),
    "series_motion": ("SeriesMotionCorrection",),
    "slice_timing": ("SliceTimingCorrection",),
    "spatial_smoothing": ("SpatialSmoothing",),
    "susceptibility_unwarp": ("SusceptibilityUnwarp",),
}
