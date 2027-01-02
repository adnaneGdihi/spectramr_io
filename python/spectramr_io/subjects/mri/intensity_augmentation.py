"""``RandomBrightness``, ``RandomContrast``, ``RandomRicianNoise`` and ``RandomMotionBlur`` (Rust
``transforms::project::intensity_aug`` and ``motion_blur``).

Each draw comes from the stage's stream in the active ``draw_scope``. ``RandomMotionBlur``'s
direction is drawn from the scope's root and the instance's key, so it is fixed for every sample,
pass and worker of a run and differs between instances. The key counts the instances built in the
process; a pickle keeps it.
"""

from __future__ import annotations

import itertools

from spectramr_io.subjects.transform import IntensityTransform, NativeStage

_INSTANCES = itertools.count()


class RandomBrightness(NativeStage, IntensityTransform):
    """Multiply each image by a factor drawn from ``brightness_range``."""

    _plane_stage = "RandomBrightness"

    def __init__(self, brightness_range: tuple[float, float], p: float = 1.0, **kwargs):
        super().__init__(p=p, **kwargs)
        self.brightness_range = brightness_range


class RandomContrast(NativeStage, IntensityTransform):
    """Scale each image about its mean by a factor drawn from ``contrast_range``."""

    _plane_stage = "RandomContrast"

    def __init__(self, contrast_range: tuple[float, float], p: float = 1.0, **kwargs):
        super().__init__(p=p, **kwargs)
        self.contrast_range = contrast_range


class RandomRicianNoise(NativeStage, IntensityTransform):
    """Magnitude of each image plus complex Gaussian noise of scale ``noise_level``."""

    _plane_stage = "RandomRicianNoise"

    def __init__(self, noise_level: float, p: float = 1.0, **kwargs):
        super().__init__(p=p, **kwargs)
        self.noise_level = noise_level


class RandomMotionBlur(NativeStage, IntensityTransform):
    """Correlate each image with a 3-D kernel along one direction, fixed per instance."""

    _plane_stage = "RandomMotionBlur"

    def __init__(
        self, motion_intensity: float, blur_kernel_size: int = 5, p: float = 1.0, **kwargs
    ):
        super().__init__(p=p, **kwargs)
        self.motion_intensity = motion_intensity
        self.blur_kernel_size = blur_kernel_size
        self.instance_key = str(next(_INSTANCES))
