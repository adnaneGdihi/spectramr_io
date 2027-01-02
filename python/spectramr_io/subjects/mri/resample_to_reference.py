"""``_ResampleToReferenceTransform``: every image of a subject on the grid of one of them.

``grid_step(reference, name, grids)`` decides per image, from ``{name: ((X, Y, Z), affine)}``, and
returns ``keep`` or ``resample``. A resample is ``Resample`` with the reference image as its target;
an image that is kept keeps its affine (``EnsureSpatialConsistency`` gives all images one). In a
chain the transform is a Python step, since the walk needs every image."""

from __future__ import annotations

from collections.abc import Callable

from spectramr_io.subjects.resample import Resample
from spectramr_io.subjects.subject import Subject
from spectramr_io.subjects.transform import Transform

GridStep = Callable[[str, str, dict], str]


class _ResampleToReferenceTransform(Transform):
    #: Keys tried in order to find the reference image; without one it is the first image.
    _REFERENCE_PRIORITY = ("image", "input", "kspace")

    def __init__(self, grid_step: GridStep, **kwargs):
        super().__init__(**kwargs)
        self.grid_step = grid_step

    def _steps(self, grids: dict) -> tuple[str, dict[str, str]]:
        """The reference image, and what each other image needs (``grid_step``)."""
        ref = next((c for c in self._REFERENCE_PRIORITY if c in grids), next(iter(grids)))
        steps = {n: self.grid_step(ref, n, grids) for n in grids if n != ref}
        if unknown := set(steps.values()) - {"keep", "resample"}:
            raise ValueError(f"grid_step returns keep or resample, got {sorted(unknown)}")
        return ref, steps

    def apply_transform(self, subject: Subject) -> Subject:
        names = subject.get_images_names()
        if len(names) < 2:
            return subject
        ref_name, steps = self._steps(
            {n: (subject[n].spatial_shape, subject[n].affine) for n in names}
        )
        ref = subject[ref_name]
        for name, step in steps.items():
            if step == "resample":
                subject = Resample(target=ref, include=[name])(subject)
        return subject

    def _plane_keeps(self, images: dict) -> bool:
        """Whether the walk leaves these images (``{name: ((C, X, Y, Z), affine)}``) as they are."""
        if len(images) < 2:
            return True
        _, steps = self._steps({n: (tuple(shape[1:]), a) for n, (shape, a) in images.items()})
        return set(steps.values()) == {"keep"}

    # Every branch replaces images and writes into none, so the call needs no deep copy.
    _plane_native_apply = apply_transform
