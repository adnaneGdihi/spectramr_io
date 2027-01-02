"""``NonCartesianSimulationTransform``: an image resampled along a non-Cartesian trajectory."""

from __future__ import annotations

from typing import Any

from spectramr_io import _native as native
from spectramr_io.subjects.transform import NativeStage, Transform


class NonCartesianSimulationTransform(NativeStage, Transform):
    """``input`` becomes the density-compensated adjoint NUFFT of its own samples.

    ``pattern`` is ``radial``, ``golden_angle``, ``spiral`` or ``epi``. Also writes
    ``measured_kspace``, ``trajectory`` and ``dcf``, and ``target`` (the image before) when the
    subject has none. The noise comes from the sample's own stream. The trajectory and the NUFFT
    plan are built once per image size.
    """

    _plane_stage = "NonCartesianSimulationTransform"

    def __init__(
        self,
        pattern: str = "spiral",
        im_size: tuple[int, int] | None = None,
        acceleration: float = 4.0,
        enable_noise: bool = False,
        noise_level: float = 0.0,
        **kwargs: Any,
    ) -> None:
        if kwargs:
            raise ValueError(
                f"NonCartesianSimulationTransform on the plane takes no extra keywords; got "
                f"{sorted(kwargs)}"
            )
        super().__init__()
        self.pattern = pattern
        self.im_size = im_size
        self.acceleration = acceleration
        self.enable_noise = enable_noise
        self.noise_level = noise_level
        self._im_size = None if im_size is None else tuple(int(v) for v in im_size)
        self._native_core = native.NonCartesianCore(pattern, float(acceleration))

    def _plane_options(self) -> dict[str, object]:
        return {
            "acquisitions": self._native_core,
            "im_size": self._im_size,
            "enable_noise": self.enable_noise,
            "noise_level": self.noise_level,
        }
