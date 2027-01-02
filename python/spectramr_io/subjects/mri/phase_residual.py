"""``PhaseResidualTransform``: the phase of an image without its smooth background."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr_io import _native as native
from spectramr_io.subjects.transform import NativeStage, Transform


class PhaseResidualTransform(NativeStage, Transform):
    """The phase minus that of its ``kernel_size`` box mean over the plane, wrapped to ``(-pi, pi]``.

    Each key is a complex image, or a real one whose first half of the channels is the real part.
    One key writes ``output_key``, several write ``<output_key>_<key>``; a key the subject lacks is
    skipped.
    """

    _plane_stage = "PhaseResidualTransform"

    def __init__(
        self,
        kernel_size: int = 9,
        keys: Sequence[str] = ("input",),
        output_key: str = "phase_residual",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(
            self._plane_stage,
            {"kernel_size": kernel_size, "keys": keys, "output_key": output_key},
        )
        self.kernel_size = int(kernel_size)
        self.keys = tuple(keys)
        self.output_key = output_key
