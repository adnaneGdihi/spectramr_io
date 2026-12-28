"""From the samples of a Cartesian play to an image, with the coils on the same grid: what the analyses of the twin's branches share."""

from __future__ import annotations

from typing import Any

__all__ = ["centred_image", "image_coils", "voxel_mean"]


def centred_image(kspace: Any) -> Any:
    """The image of centred ``kspace`` ``(..., ny, nx)``, scaled as ``torch.fft.ifft2``."""
    import torch

    k = torch.fft.ifftshift(kspace, dim=(-2, -1))
    return torch.fft.fftshift(torch.fft.ifft2(k), dim=(-2, -1))


def voxel_mean(cells: Any, over: int) -> Any:
    """``(..., ny, nx)``: the mean of real ``cells`` ``(..., h, w)`` over voxels of ``over`` cells a side."""
    from torch.nn.functional import avg_pool2d

    means = avg_pool2d(cells.reshape(-1, *cells.shape[-2:]), over)
    return means.reshape(*cells.shape[:-2], *means.shape[-2:])


def image_coils(scanner: Any, maps: Any, matrix: tuple[int, int]) -> Any:
    """The coils of ``scanner`` as means over the voxels of an image of ``matrix``, complex64 ``(coil, ny, nx)``."""
    import torch

    from spectramr_io.scanner_twin import object_coils

    coils, across = object_coils(scanner, maps, matrix), maps.pd.shape[0] // matrix[0]
    return torch.complex(voxel_mean(coils.real, across), voxel_mean(coils.imag, across))
