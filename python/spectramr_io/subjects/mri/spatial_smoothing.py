"""``spatial_smoothing``: a Gaussian of a given full width at half maximum in millimetres, on every
volume of an image (``spectramr_io.fmri.smooth``)."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr_io import fmri
from spectramr_io.subjects.mri.volume_options import names_of, positive
from spectramr_io.subjects.mri.volume_step import VolumeItem, VolumeStep

__all__ = ["SpatialSmoothing"]

_USER = "spatial_smoothing"


class SpatialSmoothing(VolumeStep):
    """Each image of ``images``; inside ``mask`` alone when one is named, 0 outside it."""

    user = _USER

    def __init__(
        self, fwhm_mm: float, images: Sequence[str] = ("input",), mask: str | None = None
    ) -> None:
        super().__init__()
        positive(_USER, fwhm_mm=fwhm_mm)
        self.fwhm_mm, self.mask = float(fwhm_mm), mask
        self.images = names_of(_USER, "images", images, some=True)
        self.args_names = ["fwhm_mm", "images", "mask"]

    def check(self, item: VolumeItem) -> None:
        for name in item.present(self.images):
            item.real(name)
            item.grid(name, fewest=1)

    def run(self, item: VolumeItem) -> None:
        for name in item.present(self.images):
            data = item.image(name).data
            mask = None if self.mask is None else item.mask(self.mask, name)
            series = data.float().movedim(0, -1).contiguous()
            out = fmri.smooth(series, item.grid(name, fewest=1), self.fwhm_mm, mask=mask)
            item.write(name, out.movedim(-1, 0).contiguous())
