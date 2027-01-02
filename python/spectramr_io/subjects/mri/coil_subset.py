"""``CoilDropout`` and ``CoilSubset``: some coils of every coil image set to zero.

The maps are renormalised to unit coil-RSS over the kept coils, the rows and columns of
``noise_covariance`` of a dropped coil are zero, and ``coil_keep`` holds the kept coils.
``CoilDropout`` draws its keep set per sample from the stream ``"CoilDropout"``.
"""

from __future__ import annotations

from collections.abc import Sequence

from spectramr_io import _native as native
from spectramr_io.subjects.mri.keys import (
    COIL_KEEP_KEY,
    FULL_COIL_REFERENCE_KEY,
    NON_COIL_KEYS,
)
from spectramr_io.subjects.transform import NativeStage, Transform

_DROPPED = "zeroed in every coil key; maps unit coil-RSS; Sigma rows/cols zero"


class CoilDropout(NativeStage, Transform):
    """Keeps between ``min_coils`` and ``C - 1`` random coils, with probability ``probability``."""

    _plane_stage = "CoilDropout"
    _non_coil_keys = NON_COIL_KEYS

    def __init__(self, *, probability: float, min_coils: int = 2) -> None:
        super().__init__()
        native.plane_project_check(
            "CoilDropout", {"probability": probability, "min_coils": min_coils}
        )
        self.drop_probability = float(probability)
        self.min_coils = int(min_coils)

    def _plane_options(self) -> dict[str, object]:
        return {
            "probability": self.drop_probability,
            "min_coils": self.min_coils,
            "non_coil_keys": list(self._non_coil_keys),
        }

    def applied_record(self) -> dict[str, str]:
        """The declared draw; with loader workers this main-process copy never runs."""
        return {
            "probability": f"{self.drop_probability:g}",
            "min_coils": str(self.min_coils),
            "draw": "per sample: kept count uniform in [min_coils, C-1], coils uniform",
            "dropped_coils": _DROPPED,
            "publishes": COIL_KEEP_KEY,
        }


class CoilSubset(NativeStage, Transform):
    """Keeps the coils ``keep``; ``reference="full"`` also keeps the target of every coil."""

    _plane_stage = "CoilSubset"
    _non_coil_keys = NON_COIL_KEYS

    def __init__(self, *, keep: Sequence[int], reference: str = "full") -> None:
        super().__init__()
        native.plane_project_check("CoilSubset", {"keep": keep, "reference": reference})
        self.kept_coils = tuple(int(i) for i in keep)
        self.reference = reference

    def _plane_options(self) -> dict[str, object]:
        return {
            "keep": self.kept_coils,
            "reference": self.reference,
            "non_coil_keys": list(self._non_coil_keys),
        }

    def applied_record(self) -> dict[str, str]:
        """The declared subset, the same in every worker and on every pass."""
        return {
            "keep": ",".join(str(i) for i in self.kept_coils),
            "dropped_coils": _DROPPED,
            "publishes": COIL_KEEP_KEY
            + (f", {FULL_COIL_REFERENCE_KEY}" if self.reference == "full" else ""),
            "reference": self.reference,
        }
