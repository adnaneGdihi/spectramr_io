"""From the samples of a Cartesian play to an image, with the coils on the same grid: what the analyses of the twin's branches share."""

from __future__ import annotations

from typing import Any

__all__ = ["centred_image", "image_coils"]


def centred_image(kspace: Any) -> Any:
    """The image of centred ``kspace`` ``(..., ny, nx)``, scaled as ``torch.fft.ifft2``."""
    import torch

    k = torch.fft.ifftshift(kspace, dim=(-2, -1))
    return torch.fft.fftshift(torch.fft.ifft2(k), dim=(-2, -1))


def image_coils(scanner: Any, maps: Any, matrix: tuple[int, int]) -> Any:
    """The coils of ``scanner`` as means over the voxels of an image of ``matrix``, complex64 ``(coil, ny, nx)``."""
    import torch
    from torch.nn.functional import avg_pool2d

    from spectramr_io.scanner_twin import object_coils

    coils, across = object_coils(scanner, maps, matrix), maps.pd.shape[0] // matrix[0]
    return torch.complex(avg_pool2d(coils.real, across), avg_pool2d(coils.imag, across))
