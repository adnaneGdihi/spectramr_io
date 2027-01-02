"""``Subject`` over the Rust ``SubjectCore``: torchio's constructor, copy and history replay.

Item access, attribute mirroring, image queries, consistency checks, deep copy and pickling
are the core's; this class adds the constructor, ``copy`` (shallow, as the owner's) and the
history replay, which needs the transform classes by name.
"""

from __future__ import annotations

from collections.abc import Mapping

from spectramr_io import _native as native

#: The history entry of a call that ran on a CUDA device, whose drawn parameters are not kept.
DEVICE_STEP = "<device>"


def _by_name(cls: type) -> dict[str, type]:
    """The classes below ``cls``; of a class and its subclass with one name, the subclass, whose
    arguments the history holds."""
    found: dict[str, type] = {}
    for sub in cls.__subclasses__():
        found |= {sub.__name__: sub} | _by_name(sub)
    return found


class Subject(native.SubjectCore):
    #: Which names are one image, once ``image_names.record_names`` has read it. On the class,
    #: since the readers make a subject without ``__init__``.
    one_image: dict | None = None

    def __init__(self, *args: Mapping[str, object], **kwargs: object):
        if args:
            if len(args) == 1 and isinstance(args[0], Mapping):
                kwargs.update(args[0])
            else:
                raise ValueError("Only one dictionary as positional argument is allowed")
        super().__init__(**kwargs)
        if not self.get_images(intensity_only=False):
            raise TypeError("A subject without images cannot be created")
        self.update_attributes()
        self.applied_transforms: list = []

    def __repr__(self) -> str:
        n = len(self.get_images(intensity_only=False))
        return f"{type(self).__name__}(Keys: {tuple(self.keys())}; images: {n})"

    def copy(self) -> Subject:
        """Shallow: the copy holds the same ``Image`` objects."""
        new = type(self)(dict(self))
        new.applied_transforms = list(self.applied_transforms)
        new._plane_draws = self._plane_draws
        new.one_image = self.one_image
        return new

    def to(self, device) -> Subject:
        """A copy with every image on ``device``; transforms called on it run there."""
        from spectramr_io.subjects.image import Image
        from spectramr_io.transfer import to_device

        images = {k: v for k, v in self.items() if isinstance(v, Image)}
        # In one call, so images that share a buffer still do.
        moved = to_device({k: v.data for k, v in images.items()}, device, non_blocking=False)
        new = self.copy()
        for name, v in images.items():
            new[name] = v._with_data(moved[name])
        new.update_attributes()
        return new

    @property
    def history(self):
        return self.get_applied_transforms()

    def get_applied_transforms(self, ignore_intensity: bool = False, image_interpolation=None):
        from spectramr_io.subjects.transform import IntensityTransform, Transform

        by_name = _by_name(Transform)
        transforms = []
        for name, arguments in self.applied_transforms:
            if name == DEVICE_STEP:
                raise RuntimeError(
                    "a transform ran on a CUDA device, which keeps no parameters to replay; run it "
                    "on the CPU to get a history"
                )
            transform = by_name[name](**arguments)
            if ignore_intensity and isinstance(transform, IntensityTransform):
                continue
            if hasattr(transform, "image_interpolation") and image_interpolation is not None:
                transform.image_interpolation = transform.parse_interpolation(image_interpolation)
            transforms.append(transform)
        return transforms

    def get_composed_history(self, ignore_intensity: bool = False, image_interpolation=None):
        from spectramr_io.subjects.compose import Compose

        return Compose(self.get_applied_transforms(ignore_intensity, image_interpolation))
