"""``CoilCombineTransform``: the coils of k-space combined into one image; and
``ComplexToRealTransform``: complex coils as interleaved real and imaginary channels.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from spectramr_io import _native as native
from spectramr_io.subjects.mri.keys import MEASURED_KSPACE_KEY
from spectramr_io.subjects.transform import NativeStage, Transform

#: Images ``CoilCombineTransform`` combines; ``kspace_source`` (the source contrast) is combined
#: like the target, so both are cropped as images of the same geometry.
COIL_COMBINE_KSPACE_KEYS: tuple[str, ...] = (
    "kspace", "kspace_sub", "kspace_full", MEASURED_KSPACE_KEY, "input", "target", "kspace_source"
)  # fmt: skip

#: Images ``ComplexToRealTransform`` interleaves.
COMPLEX_TO_REAL_KEYS = set(COIL_COMBINE_KSPACE_KEYS) - {"kspace_source"}


class ComplexToRealTransform(NativeStage, Transform):
    """``(C, ...)`` complex to ``(2C, ...)`` real, pairs adjacent when ``interleave``.

    A complex128 image becomes float32; a subclass with ``_interleaved_dtype = "source"`` keeps
    float64. Such a subclass names ``_plane_stage`` again, or a chain runs it as a Python step.
    """

    _plane_stage = "ComplexToRealTransform"
    _interleaved_dtype = "float32"
    KSPACE_KEYS = COMPLEX_TO_REAL_KEYS

    def __init__(self, keys: list[str] | None = None, interleave: bool = True):
        super().__init__()
        self.keys = keys or list(self.KSPACE_KEYS)
        self.interleave = interleave

    def _plane_options(self) -> dict[str, object]:
        return {
            "keys": list(self.keys),
            "interleave": self.interleave,
            "interleaved_dtype": self._interleaved_dtype,
        }


class CoilCombineTransform(NativeStage, Transform):
    """Combines by root sum of squares (``rss*``) or with the maps (``sense``).

    A real image with an even channel count above two is read as interleaved coil pairs
    (``_real_input``). ``rss`` transforms its real image back to k-space, where an even slice
    count is read as real and imaginary parts of adjacent slices (``_rss_volume_pairing``;
    ``"zero_imag"`` reads it as real).
    """

    _plane_stage = "CoilCombineTransform"
    _real_input = "even_channels_are_pairs"
    _rss_volume_pairing = "slice_interleave"
    KSPACE_KEYS: ClassVar[set[str]] = set(COIL_COMBINE_KSPACE_KEYS)

    def __init__(
        self,
        method: Literal["rss", "rss_image", "rss_per_channel", "sense"] = "rss",
        keys: list[str] | None = None,
        sensitivity_key: str = "sensitivity_complex",
        channel_groups: int = 1,
    ):
        super().__init__()
        native.plane_project_check(
            "CoilCombineTransform",
            {
                "method": method,
                "keys": keys,
                "sensitivity_key": sensitivity_key,
                "channel_groups": channel_groups,
            },
        )
        self.channel_groups = channel_groups
        self.method = method
        self.keys = keys or list(self.KSPACE_KEYS)
        self.sensitivity_key = sensitivity_key

    def _plane_options(self) -> dict[str, object]:
        return {
            "method": self.method,
            "keys": list(self.keys),
            "sensitivity_key": self.sensitivity_key,
            "channel_groups": self.channel_groups,
            "real_input": self._real_input,
            "pairing": self._rss_volume_pairing,
            "mount": "chain",
            "precision": "single",
        }
