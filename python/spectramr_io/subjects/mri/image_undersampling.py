"""``RetrospectiveImageUndersampling``: the zero-filled image an undersampled scan would give."""

from __future__ import annotations

from typing import Final

from spectramr_io import _native as native
from spectramr_io.subjects.transform import NativeStage, Transform

#: The masks the stage builds. Equispaced, peripheral, radial and spiral draw nothing; the others
#: draw from a stream of fixed seed.
MASK_TYPES: Final[tuple[str, ...]] = (
    "uniform_cartesian",
    "cartesian_lines",
    "variable_density",
    "radial",
    "spiral",
    "equispaced",
    "gaussian",
    "random",
    "cartesian_peripheral",
    "sle_kappa",
)


class RetrospectiveImageUndersampling(NativeStage, Transform):
    """``image_key`` becomes ``|ifft2c(mask * fft2c(x))|``; the mask is fixed per image shape.

    Every other image, ``target_key`` among them, is left as it is. An acceleration of 1 changes
    nothing.
    """

    _plane_stage = "RetrospectiveImageUndersampling"

    def __init__(
        self,
        acceleration: float = 4.0,
        center_fraction: float = 0.08,
        mask_type: str = "cartesian_lines",
        image_key: str = "input",
        target_key: str = "target",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(
            self._plane_stage,
            {
                "acceleration": acceleration,
                "center_fraction": center_fraction,
                "mask_type": mask_type,
                "image_key": image_key,
                "target_key": target_key,
            },
        )
        if mask_type not in MASK_TYPES:
            raise ValueError(f"mask_type={mask_type!r} is not one of {list(MASK_TYPES)}")
        self.acceleration = float(acceleration)
        self.center_fraction = float(center_fraction)
        self.mask_type = mask_type
        self.image_key = image_key
        self.target_key = target_key
