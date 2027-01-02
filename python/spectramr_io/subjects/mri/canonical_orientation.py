"""``canonical_orientation``: every image and label of a sample turned to RAS+, each by its own affine.

A scan reaches the loader in the axis order of its file, so DICOM, the NIfTI a converter writes and
another scanner's NIfTI may be mirrored or permuted against one another. The turn moves voxels, bitwise,
on the device that holds them (``spectramr_io.reorient.canonical_tensor``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr_io.reorient import canonical_shape, canonical_tensor
from spectramr_io.subjects.mri.volume_step import VolumeItem, VolumeStep, regridding_steps

__all__ = ["CanonicalOrientation", "turns_to_canonical"]

_USER = "canonical_orientation"


class CanonicalOrientation(VolumeStep):
    """Oblique scans keep their obliquity: axes are permuted and reversed, never resampled."""

    user = _USER
    regrids = True

    def __init__(self) -> None:
        super().__init__()
        self.args_names = []

    def check(self, item: VolumeItem) -> None:
        names = list(item.images)
        if left := item.left_out(names):
            raise ValueError(
                f"{_USER}: {left} lie on the scan's grid and carry no affine to turn by"
            )
        item.refuse_directions()

    def places_after(self, places: Mapping[str, Any]) -> Mapping[str, Any]:
        return {name: canonical_shape(*place) for name, place in places.items()}

    def outline(self, item: VolumeItem) -> None:
        for name in item.present(list(item.images)):
            image = item.images[name]
            shape, affine = canonical_shape(image.data.shape[1:], image.affine)
            item.write(name, image.data.new_zeros((image.data.shape[0], *shape)), affine)

    def run(self, item: VolumeItem) -> None:
        for name in item.present(list(item.images)):
            image = item.images[name]
            item.write(name, *canonical_tensor(image.data, image.affine)[:2])


def turns_to_canonical(chain: Any) -> bool:
    """Whether ``chain`` serves its samples in RAS+, whatever the axis order of their files."""
    return any(isinstance(m, CanonicalOrientation) for m in regridding_steps(chain))
