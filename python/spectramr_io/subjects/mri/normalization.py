"""Intensity normalization of images and of k-space (Rust ``transforms::project::normalize`` and
``kspace_norm``).

The z-score divides by the SD plus ``eps``, so an image of one value becomes zeros. A real image with
an even channel count is read as Re/Im pairs when its magnitude is taken. ``center_fraction`` cuts
axes 1 and 2 of the magnitude, which for real interleaved k-space are the pair axis, of size 1, and
``H``.
"""

from __future__ import annotations

from spectramr_io.subjects.mri.keys import FULL_COIL_REFERENCE_KEY, MEASURED_KSPACE_KEY
from spectramr_io.subjects.transform import NativeStage, Transform

__all__ = [
    "IMAGE_NORMALIZATION_KEYS",
    "KSPACE_NORMALIZATION_IMAGE_KEYS",
    "KSPACE_NORMALIZATION_KEYS",
    "KSPACE_SCALE_DOMAINS",
    "KSPACE_SCALE_REFERENCES",
    "NORMALIZATION_STRATEGIES",
    "SOURCE_KSPACE_KEYS",
    "ImageNormalizationTransform",
    "KSpaceNormalizationTransform",
]

#: Image-domain keys ``ImageNormalizationTransform`` normalizes.
IMAGE_NORMALIZATION_KEYS = {"input", "target", "image", "mri", "gt"}

#: Images ``KSpaceNormalizationTransform`` scales, all by one factor: a model is graded on
#: ``input_alt``, ``target_alt`` and the held-out repetitions in the units of its input.
KSPACE_NORMALIZATION_KEYS = {
    "kspace",
    "kspace_sub",
    "kspace_full",
    MEASURED_KSPACE_KEY,
    "input",
    "input_alt",
    "heldout_a",
    "heldout_b",
    "target",
    "target_alt",
    FULL_COIL_REFERENCE_KEY,
}

#: Image-domain keys ``KSpaceNormalizationTransform`` leaves unscaled.
KSPACE_NORMALIZATION_IMAGE_KEYS = {"image", "mri", "gt"}

#: Second-contrast images. They take their own scale and never supply the reference.
SOURCE_KSPACE_KEYS = frozenset({"kspace_source"})

NORMALIZATION_STRATEGIES = ("percentile", "zscore", "minmax", "none")

#: Where the k-space scale is measured: on all of k-space, on the image, on the image of the centred
#: band of phase-encode lines, or on that of the centred window.
KSPACE_SCALE_DOMAINS = ("kspace", "image", "acs", "acs_window")

#: The image the scale is measured on: ``target`` reads ``kspace``, ``target``, then ``input``;
#: ``input`` is what a deployed model has.
KSPACE_SCALE_REFERENCES = ("target", "input")


def _known(what: str, value: str, names: tuple[str, ...]) -> str:
    if value not in names:
        raise ValueError(f"unknown {what} {value!r}; known: {list(names)}")
    return value


class ImageNormalizationTransform(NativeStage, Transform):
    """Normalize the image-domain keys by ``strategy``.

    ``percentile`` divides by that quantile (0 to 1) of the magnitude, at least ``min_scale``, maps to
    ``out_range`` and clips there with ``clamp``; ``minmax`` maps to ``out_range``; ``zscore`` gives
    mean 0 and SD 1. ``source`` is stamped on the subject as ``image_normalization_source``.
    """

    _plane_stage = "ImageNormalizationTransform"
    _zero_std = "add_eps"
    _magnitude = "owner_layouts"
    IMAGE_KEYS = IMAGE_NORMALIZATION_KEYS

    def __init__(
        self,
        strategy: str,
        percentile: float = 0.99,
        out_range: tuple[float, float] = (0.0, 1.0),
        eps: float = 1e-8,
        clamp: bool = True,
        min_scale: float = 0.0,
        source: str = "declared",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.strategy = _known("normalization strategy", strategy, NORMALIZATION_STRATEGIES)
        self.percentile, self.eps = percentile, eps
        self.out_range = tuple(out_range)
        self.clamp, self.min_scale = clamp, min_scale
        self.source = source

    def _plane_options(self) -> dict[str, object]:
        names = ("strategy", "eps", "out_range", "percentile", "clamp", "min_scale", "source")
        options = {name: getattr(self, name) for name in names}
        return {**options, "zero_std": self._zero_std, "magnitude": self._magnitude}


class KSpaceNormalizationTransform(NativeStage, Transform):
    """Divide every k-space image by one scale: a quantile of the magnitude in ``scale_domain`` of
    the image ``scale_reference`` names. The scale is stamped on the subject.

    ``center_fraction`` limits the quantile to the centre of k-space; the domains ``acs`` and
    ``acs_window`` need it, and ``acs`` needs ``phase_encode_axis`` (-1 or -2 of the ``(H, W)``
    plane) too. ``log_scaling`` then compresses the divided magnitude by ``log1p``.
    """

    _plane_stage = "KSpaceNormalizationTransform"
    _patch_dims = "owner_magnitude_shape"
    KSPACE_KEYS = KSPACE_NORMALIZATION_KEYS
    IMAGE_KEYS = KSPACE_NORMALIZATION_IMAGE_KEYS
    SOURCE_KSPACE_KEYS = SOURCE_KSPACE_KEYS

    def __init__(
        self,
        percentile: float = 0.99,
        eps: float = 1e-8,
        log_scaling: bool = False,
        center_fraction: float | None = None,
        scale_domain: str = "kspace",
        phase_encode_axis: int | None = None,
        scale_reference: str = "target",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.scale_reference = _known("scale_reference", scale_reference, KSPACE_SCALE_REFERENCES)
        self.scale_domain = _known("scale_domain", scale_domain, KSPACE_SCALE_DOMAINS)
        if scale_domain in ("acs", "acs_window") and not (
            center_fraction is not None and 0.0 < center_fraction <= 1.0
        ):
            raise ValueError(
                f"scale_domain={scale_domain!r} reads a centred calibration region and needs "
                f"center_fraction in (0, 1], got {center_fraction!r}"
            )
        if scale_domain == "acs" and phase_encode_axis not in (-1, -2):
            raise ValueError(
                "scale_domain='acs' reads a band of phase-encode lines and needs "
                f"phase_encode_axis -1 or -2, got {phase_encode_axis!r}"
            )
        self.percentile, self.eps = percentile, eps
        self.log_scaling = log_scaling
        self.center_fraction = center_fraction
        self.phase_encode_axis = phase_encode_axis

    def _plane_options(self) -> dict[str, object]:
        names = ("percentile", "eps", "log_scaling", "center_fraction", "scale_domain")
        names += ("phase_encode_axis", "scale_reference")
        return {**{n: getattr(self, n) for n in names}, "patch_dims": self._patch_dims}
