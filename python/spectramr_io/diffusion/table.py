"""The gradient table and the voxels of a diffusion series, shared by the diffusion fits."""

from __future__ import annotations

from typing import Any

import numpy as np

from spectramr_io.spatial.grid import Grid

#: Voxels solved at once, to bound memory.
CHUNK = 65536
#: Matrices decomposed at once.
EIGEN = 16384
#: ``(i, j)`` of the diffusion tensor as ``xx yy zz xy xz yz``, the order of ``dti_wls``.
PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def voxels(signal: Any, what: str) -> tuple[Any, tuple[int, ...]]:
    """``signal (E, *spatial)`` real as float64 ``(N, E)`` and the spatial shape."""
    import torch

    if not isinstance(signal, torch.Tensor) or signal.is_complex() or signal.dim() < 2:
        raise ValueError(f"{what}: the series must be a real tensor (E, *spatial)")
    if signal.requires_grad:
        raise ValueError(f"{what}: takes no tensor that requires grad")
    spatial = tuple(signal.shape[1:])
    return signal.reshape(signal.shape[0], -1).T.double(), spatial


def gradients(bvals: Any, bvecs: Any, n: int, device: Any, what: str) -> tuple[Any, Any]:
    """``b (E,)`` and unit ``g (E, 3)`` in float64 on ``device``, checked."""
    import torch

    b = torch.as_tensor(bvals).to(device).double()
    g = torch.as_tensor(bvecs).to(device).double()
    if b.shape != (n,) or g.shape != (n, 3):
        raise ValueError(f"{what}: needs bvals ({n},) and bvecs ({n}, 3)")
    if not (torch.isfinite(b).all() and torch.isfinite(g).all() and (b >= 0).all()):
        raise ValueError(f"{what}: bvals must be finite and >= 0, bvecs finite")
    size = g.norm(dim=1)
    weighted = b > 0.01 * b.max()
    if ((size - 1).abs()[weighted] > 1e-2).any():
        raise ValueError(f"{what}: every bvec of a diffusion weighted volume must have length 1")
    return b, g / size.clamp(min=1e-12)[:, None]


def symmetric(d: Any) -> Any:
    """``(N, 6)`` in the order of :data:`PAIRS` as ``(N, 3, 3)``."""
    return d[:, [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(-1, 3, 3)


def tensor_design(b: Any, g: Any) -> Any:
    """``(E, 7)`` of ``ln S = ln S0 - b g' D g``."""
    import torch

    columns = [-b * g[:, i] * g[:, j] * (1 if i == j else 2) for i, j in PAIRS]
    return torch.stack([torch.ones_like(b), *columns], 1)


def log_tensor(logs: Any, design: Any) -> Any:
    """The tensor ``(N, 3, 3)`` of each voxel by least squares of its log signals ``(N, E)``."""
    import torch

    return symmetric((logs @ torch.linalg.pinv(design).T)[:, 1:])


def eigen(tensors: Any) -> tuple[Any, Any]:
    """``torch.linalg.eigh`` of small symmetric matrices ``(N, n, n)``, :data:`EIGEN` at a time: cuSOLVER fails on larger batches on some
    GPUs. Each matrix is solved on its own, so the split changes no value."""
    import torch

    parts = [torch.linalg.eigh(part) for part in tensors.split(EIGEN)]
    if len(parts) == 1:
        return parts[0][0], parts[0][1]
    values, vectors = zip(*parts, strict=True)
    return torch.cat(values), torch.cat(vectors)


def anisotropy(values: Any) -> Any:
    """Fractional anisotropy of eigenvalues ``(N, 3)``."""
    import torch

    spread = ((values - values.mean(1, keepdim=True)) ** 2).sum(1)
    return torch.sqrt(1.5 * spread / (values**2).sum(1).clamp(min=1e-30))


def unflatten(x: Any, spatial: tuple[int, ...]) -> Any:
    """``(N, *tail)`` as ``(*tail, *spatial)``."""
    n = x.dim() - 1
    return x.movedim(0, -1).reshape(*x.shape[1:], *spatial) if n else x.reshape(spatial)


def _fsl_frame(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """The rotation of ``grid``'s voxel axes into LPS and FSL's signs on those axes."""
    u, _, vt = np.linalg.svd(grid.matrix[:3, :3])
    handed = np.linalg.det(grid.matrix[:3, :3]) > 0  # the sign of the NIfTI affine's determinant
    return u @ vt, np.array([-1.0 if handed else 1.0, 1.0, 1.0])


def fsl_to_lps(bvecs: Any, grid: Grid) -> np.ndarray:
    """FSL ``bvecs (N, 3)`` of an image on ``grid`` as directions in LPS patient axes.

    FSL writes them along the voxel axes, with the first component negated when the affine has a
    positive determinant (FDT user guide)."""
    rotation, sign = _fsl_frame(grid)
    return (np.asarray(bvecs, dtype=np.float64) * sign) @ rotation.T


def lps_to_fsl(bvecs: Any, grid: Grid) -> np.ndarray:
    """The inverse of :func:`fsl_to_lps`."""
    rotation, sign = _fsl_frame(grid)
    return (np.asarray(bvecs, dtype=np.float64) @ rotation) * sign
