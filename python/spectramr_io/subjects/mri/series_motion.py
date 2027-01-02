"""``series_motion_correction``: head motion of a functional series, one rigid fit per volume
(``spectramr_io.fmri.correct_motion``), with its six parameters per volume."""

from __future__ import annotations

import torch

from spectramr_io import fmri
from spectramr_io.spatial.similarity import METRICS
from spectramr_io.subjects.mri.series_target import (
    check_reference,
    follow,
    series_of,
    target_mode,
)
from spectramr_io.subjects.mri.volume_options import one_of, whole
from spectramr_io.subjects.mri.volume_step import VolumeItem, VolumeStep

__all__ = ["SeriesMotionCorrection"]

_USER = "series_motion_correction"


class SeriesMotionCorrection(VolumeStep):
    """``image`` ``(T, X, Y, Z)`` on the positions of its volume ``reference``."""

    user = _USER

    def __init__(
        self,
        image: str = "input",
        target: str | None = None,
        reference: int | None = None,
        metric: str = "correlation",
        interpolation: str = "bspline",
    ) -> None:
        super().__init__()
        self.image, self.reference = image, reference
        if reference is not None:
            whole(_USER, 0, reference=reference)
        self.target = one_of(_USER, "target", target, (None, "follow", "own", "keep"))
        self.metric = one_of(_USER, "metric", metric, tuple(METRICS))
        self.interpolation = one_of(
            _USER, "interpolation", interpolation, ("linear", "nearest", "bspline")
        )
        self.args_names = ["image", "target", "reference", "metric", "interpolation"]

    def check(self, item: VolumeItem) -> None:
        own = target_mode(item, self.image, self.target) == "own"
        for name in (self.image, *(["target"] if own else [])):
            item.grid(name)
            check_reference(item, name, self.reference)

    def outline(self, item: VolumeItem) -> None:
        series = series_of(item, self.image)
        item.put["motion_parameters"] = series.new_zeros((len(series), 6))
        item.add("motion_covered", torch.zeros_like(series[:1]), self.image, label=True)

    def run(self, item: VolumeItem) -> None:
        mode = target_mode(item, self.image, self.target)
        done = self._corrected(item, self.image)
        if mode == "own":
            self._corrected(item, "target")
        elif mode == "follow":
            follow(item, self.image, done.matrices, self.interpolation)
        item.put["motion_parameters"] = done.parameters.float()
        item.add("motion_covered", done.covered[None], self.image, label=True)

    def _corrected(self, item: VolumeItem, name: str):
        series = series_of(item, name).movedim(0, -1)
        done = fmri.correct_motion(
            series, item.grid(name), reference=self.reference, metric=self.metric,
            interpolation=self.interpolation,
        )  # fmt: skip
        item.write(name, done.series.movedim(-1, 0).contiguous())
        return done
