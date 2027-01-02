"""``HomomorphicBiasFieldDecomposition`` and ``HomomorphicBiasFieldCorrection``: the slow shading
of an image as a Gaussian low-pass of its logarithm."""

from __future__ import annotations

from typing import Any

from spectramr_io import _native as native
from spectramr_io.subjects.transform import NativeStage, Transform


class HomomorphicBiasFieldDecomposition(NativeStage, Transform):
    """Stores the low-pass of ``log(image)`` and the rest of it, each under its own key."""

    _plane_stage = "HomomorphicBiasFieldDecomposition"

    def __init__(
        self,
        epsilon: float = 1e-6,
        smoothness: float = 8.0,
        kernel_size: int = 31,
        image_key: str = "image",
        store_bias_key: str = "log_bias",
        store_anatomy_key: str = "log_anatomy",
        enabled: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(
            "HomomorphicBiasFieldDecomposition",
            {"smoothness": smoothness, "kernel_size": kernel_size},
        )
        self.epsilon = epsilon
        self.smoothness = smoothness
        self.kernel_size = kernel_size
        self.image_key = image_key
        self.store_bias_key = store_bias_key
        self.store_anatomy_key = store_anatomy_key
        self.enabled = enabled


class HomomorphicBiasFieldCorrection(NativeStage, Transform):
    """Divides the low-pass out of the image and stores its logarithm."""

    _plane_stage = "HomomorphicBiasFieldCorrection"

    def __init__(
        self,
        smoothness: float = 8.0,
        kernel_size: int = 31,
        foreground_fraction: float = 0.05,
        image_key: str = "input",
        store_bias_key: str = "input_log_bias",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        native.plane_project_check(
            "HomomorphicBiasFieldCorrection",
            {
                "smoothness": smoothness,
                "kernel_size": kernel_size,
                "foreground_fraction": foreground_fraction,
            },
        )
        self.smoothness = smoothness
        self.kernel_size = kernel_size
        self.foreground_fraction = float(foreground_fraction)
        self.image_key = image_key
        self.store_bias_key = store_bias_key
