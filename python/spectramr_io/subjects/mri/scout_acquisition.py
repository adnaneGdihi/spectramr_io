"""``ScoutAcquisitionTransform``: a low-resolution scout cut from the centre of k-space."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr_io import _native as native
from spectramr_io.subjects.transform import NativeStage, Transform


class ScoutAcquisitionTransform(NativeStage, Transform):
    """A copy of each key that keeps only its centred ``scout_resolution`` window of k-space.

    ``domain`` says what the key holds: ``kspace``, or ``image``, which is transformed there and
    back. One key writes ``scout``, several write ``scout_<key>``; a key the subject lacks is
    skipped.
    """

    _plane_stage = "ScoutAcquisitionTransform"

    def __init__(
        self,
        scout_resolution: tuple[int, int] = (32, 32),
        domain: str = "kspace",
        keys: Sequence[str] = ("input",),
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(
            self._plane_stage, {"scout_resolution": scout_resolution, "domain": domain}
        )
        self.scout_resolution = tuple(scout_resolution)
        self.domain = domain
        self.keys = tuple(keys)
