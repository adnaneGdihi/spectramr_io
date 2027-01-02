"""``PhysicsSynchronization``: k-space recomputed from an image, so the two agree."""

from __future__ import annotations

from spectramr_io import _native as native
from spectramr_io.subjects.transform import NativeStage, Transform

#: What ``kspace`` is after the stage, as its record states it.
KSPACE_DEFINITION: str = "fft2c(input)/interleaved"


class PhysicsSynchronization(NativeStage, Transform):
    """``kspace_key`` becomes ``fft2c`` of ``source_key``, each coil as a real and an imaginary channel."""

    _plane_stage = "PhysicsSynchronization"

    def __init__(
        self, *, source_key: str, kspace_key: str = "kspace", fft_norm: str = "ortho"
    ) -> None:
        super().__init__()
        native.plane_project_check(
            self._plane_stage,
            {"source_key": source_key, "kspace_key": kspace_key, "fft_norm": fft_norm},
        )
        self.fft_norm = fft_norm
        self.source_key = source_key
        self.kspace_key = kspace_key

    def applied_record(self) -> dict[str, str]:
        """What the k-space means after this stage, for provenance."""
        return {
            "kspace_definition": KSPACE_DEFINITION,
            "source_key": self.source_key,
            "kspace_key": self.kspace_key,
        }
