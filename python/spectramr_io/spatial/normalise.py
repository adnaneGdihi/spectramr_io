"""A head scan carried to a template and back: rigid, affine, then the local-correlation
deformation, with the template as the fixed image."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.spatial.deformable import invert_displacement, jacobian, register_deformable
from spectramr_io.spatial.grid import Grid
from spectramr_io.spatial.labels import transfer_labels
from spectramr_io.spatial.local_correlation import local_correlation
from spectramr_io.spatial.mask_tools import grow
from spectramr_io.spatial.matrices import invert
from spectramr_io.spatial.register import register, scaled
from spectramr_io.spatial.resample import resample_to
from spectramr_io.spatial.sampling import sample, to_index, voxel_points

__all__ = ["Normalisation", "to_template"]

_MARGIN = 5.0  # mm about the template mask in which the images are compared


@dataclass(frozen=True)
class Normalisation:
    """Both directions between a scan and a template, and how well they agree.

    ``matrix`` and ``displacement`` (on ``template_grid``) bring the scan to the template;
    ``inverse_matrix`` and ``inverse_displacement`` (on ``scan_grid``) bring the template and its
    labels to the scan. ``correlation_affine`` and ``correlation`` are the mean squared local
    correlation before and after the deformation, ``dice_affine`` and ``dice`` the overlap of the
    two masks when both were given, and ``min_jacobian`` the smallest local volume change.
    """

    matrix: np.ndarray
    displacement: Any
    inverse_matrix: np.ndarray
    inverse_displacement: Any
    template_grid: Grid
    scan_grid: Grid
    correlation_affine: float
    correlation: float
    dice_affine: float | None
    dice: float | None
    min_jacobian: float

    def to_template(self, image: Any, *, interpolation: str = "linear") -> Any:
        """``image`` ``(..., X, Y, Z)`` of the scan on the template's grid."""
        return resample_to(
            image, self.scan_grid, self.template_grid, self.matrix,
            displacement=self.displacement, interpolation=interpolation,
        )  # fmt: skip

    def to_scan(self, image: Any, *, interpolation: str = "linear") -> Any:
        """``image`` ``(..., X, Y, Z)`` of the template on the scan's grid."""
        return resample_to(
            image, self.template_grid, self.scan_grid, self.inverse_matrix,
            displacement=self.inverse_displacement, interpolation=interpolation,
        )  # fmt: skip

    def labels_to_scan(self, labels: Any, *, method: str = "linear") -> Any:
        """The atlas ``labels`` of the template on the scan's grid (``transfer_labels``)."""
        return transfer_labels(
            labels, self.template_grid, self.scan_grid, self.inverse_matrix,
            displacement=self.inverse_displacement, method=method,
        )  # fmt: skip


def _inverse(matrix: np.ndarray, displacement: Any, template_grid: Grid, scan_grid: Grid) -> Any:
    """The inverse on the scan's grid: ``x = T^-1 y + v(T^-1 y)`` is ``T^-1 (y + A v(T^-1 y))``."""
    import torch

    back = invert_displacement(displacement, template_grid)
    c = scan_grid.centre
    at = to_index(voxel_points(scan_grid, back, c), template_grid, invert(matrix), c)
    turn = torch.as_tensor(matrix[:3, :3], dtype=back.dtype, device=back.device)
    return torch.einsum("ab,bxyz->axyz", turn, sample(back, at)[0])


def to_template(
    scan: Any,
    scan_grid: Grid,
    template: Any,
    template_grid: Grid,
    *,
    scan_mask: Any = None,
    template_mask: Any = None,
    iterations: tuple[int, ...] = (100, 100, 50),
    smoothing_mm: float | None = None,
    radius: int = 2,
) -> Normalisation:
    """Registers ``scan`` to ``template``, two real volumes ``(X, Y, Z)`` of heads on one device;
    their contrasts and people may differ.

    With ``template_mask`` alone the images are compared only near it. With ``scan_mask`` too, both
    are cut to their brains first (brain to brain) and the overlap of the masks is reported.
    ``iterations``, ``smoothing_mm`` and ``radius`` go to ``register_deformable``. Lesions are not
    modelled: a region with no counterpart in the template is deformed like any other.
    """
    import torch

    scan_grid.check(scan, "scan", one=True)
    template_grid.check(template, "template", one=True)
    if scan_mask is not None and template_mask is None:
        raise ValueError("scan_mask needs template_mask: both images are then cut to the brain")
    fixed, moving, near = template.float(), scan.float(), None
    if template_mask is not None:
        template_grid.check(template_mask.float(), "template_mask", one=True)
        template_mask = template_mask > 0.5
        near = grow(template_mask, template_grid.spacing, _MARGIN)
    if scan_mask is not None:
        scan_grid.check(scan_mask.float(), "scan_mask", one=True)
        fixed, moving = fixed * template_mask, moving * (scan_mask > 0.5)

    pair = (fixed, template_grid, moving, scan_grid)
    rigid = register(*pair, fixed_mask=near)
    affine = register(*pair, kind="affine", initial=rigid.matrix, fixed_mask=near)
    matrix = affine.matrix
    field = register_deformable(
        *pair, matrix, metric="local_correlation", iterations=iterations,
        smoothing_mm=smoothing_mm, radius=radius, fixed_mask=near,
    )  # fmt: skip

    measure = local_correlation(scaled(fixed), radius)
    inside = near if near is not None else scaled(fixed) > 0.05
    moving01 = scaled(moving)

    def agreement(d: Any) -> tuple[Any, Any]:
        laid = resample_to(moving01, scan_grid, template_grid, matrix, displacement=d)
        r = (measure(laid)[0] * inside).sum() / inside.sum().clamp(min=1)
        if scan_mask is None:
            return r, r.new_zeros(())
        m = resample_to(
            (scan_mask > 0.5).float(), scan_grid, template_grid, matrix,
            displacement=d, interpolation="nearest",
        ) > 0.5  # fmt: skip
        return r, 2 * (m & template_mask).sum() / (m.sum() + template_mask.sum()).clamp(min=1)

    r0, d0 = agreement(torch.zeros_like(field))
    r1, d1 = agreement(field)
    low = jacobian(field, template_grid).amin()
    r0, d0, r1, d1, low = torch.stack([v.double() for v in (r0, d0, r1, d1, low)]).tolist()
    return Normalisation(
        matrix, field, invert(matrix), _inverse(matrix, field, template_grid, scan_grid),
        template_grid, scan_grid, r0, r1,
        None if scan_mask is None else d0, None if scan_mask is None else d1, low,
    )  # fmt: skip
