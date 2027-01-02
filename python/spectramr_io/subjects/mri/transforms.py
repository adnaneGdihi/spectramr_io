"""``NormalizeTransform``: ``(x - mean) / std`` with given numbers (``kernels::norm::map``)."""

from __future__ import annotations

from typing import Any

import torch

from spectramr_io import _native as native
from spectramr_io import dispatch
from spectramr_io.subjects.transform import IntensityTransform

__all__ = ["NormalizeTransform"]


class NormalizeTransform(IntensityTransform):
    """``(x - mean) / std`` in float32 or float64, each operation rounded as torch's scalar ops.

    A bare tensor may have any shape and returns a tensor; a subject's intensity images are each
    normalized. Integer and bool data are lifted to float32, as torch promotes them. Other dtypes,
    CUDA and autograd tensors are refused by name: the kernel runs on the CPU only.
    """

    def __init__(self, mean: float, std: float, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.mean = mean
        self.std = std
        self.args_names = ["mean", "std"]

    def __call__(self, data: Any) -> Any:
        return self.forward(data) if isinstance(data, torch.Tensor) else super().__call__(data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.requires_grad or dispatch.by_backend(x, {"cpu": False, "cuda": True}):
            raise ValueError(
                "NormalizeTransform on the plane runs on CPU tensors without autograd, got "
                f"{x.device} requires_grad={x.requires_grad}"
            )
        if not (x.is_floating_point() or x.is_complex()):
            x = x.to(torch.float32)
        if x.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"NormalizeTransform on the plane reads float32 or float64, not {x.dtype}"
            )
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        steps = [("sub", float(self.mean)), ("div", float(self.std))]
        native.map_into(x.contiguous().numpy(), out.numpy(), steps)
        return out

    def apply_transform(self, subject: Any) -> Any:
        for image in self.get_images(subject):
            image.set_data(self.forward(image.data))
        return subject
