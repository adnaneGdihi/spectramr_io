"""A real head as the object of the simulator: the shares of five tissues in every voxel, from one T1-weighted volume.

:func:`head_from_t1w` finds the brain and the head and divides out the shading; :meth:`MeasuredHead.shares` cuts a slice of any
thickness and grid; :func:`object_from_shares` gives each tissue its values at the field of the scan, and :func:`play_shares` plays
them. Outlines are those of a person, so the folds, the sulci and the mixing in a thick slice are real; the contrast is SIMULATED.

The split is a threshold on brightness, not a segmentation for measuring volumes: deep grey matter reads as partly white, and bone
and air are both empty. Give :func:`object_from_shares` the classes of a segmentation of your own where that matters.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io.fat_spectrum import FatLine, fat_lines, sum_of_plays
from spectramr_io.measured_labels import class_values
from spectramr_io.tissue_maps import Slab, TissueMaps, slab

__all__ = ["SHARE_NAMES", "MeasuredHead", "head_from_t1w", "object_from_shares", "play_shares"]

#: The classes of :meth:`MeasuredHead.shares`, in order.
SHARE_NAMES = ("white_matter", "cortical_grey", "csf", "fat", "muscle")
#: Chemical shift of fat, as in the patient twin.
_FAT_PPM = -3.4
#: The masks and the shading are found on cells of this size.
_COARSE_MM = 2.0


@dataclass(frozen=True)
class MeasuredHead:
    """``image`` ``(z, y, x)``, axes to the vertex, to the back and across, with white matter at 1. ``masks`` ``(3, z, y, x)`` on 2 mm
    cells: the brain, the whole head and the brain with a margin. ``top_mm`` is the height of the top of the brain."""

    image: Any
    masks: Any
    voxel_mm: tuple[float, float, float]
    top_mm: float
    grey: float
    fluid: float

    def shares(
        self,
        below_top_mm: float,
        *,
        slice_mm: float,
        fov_mm: tuple[float, float],
        shape: tuple[int, int],
        turned: bool = False,
        layers: int | None = None,
    ) -> Any:
        """``(class, h, w)`` float32 shares of :data:`SHARE_NAMES` in an axial slice whose middle lies ``below_top_mm`` under the top of
        the brain, averaged over ``slice_mm`` (``layers``: one per millimetre). The image runs to the back along ``h``, or along ``w``
        with ``turned``, for phase encoding from left to right. It is centred on the brain. What is missing from 1 is bone or air."""
        import torch

        n = max(1, round(slice_mm)) if layers is None else layers
        if n < 1 or not slice_mm > 0 or not math.isfinite(below_top_mm):
            raise ValueError(
                "shares: needs a finite depth, a positive slice_mm and at least one layer"
            )
        device = self.image.device
        middle = self.top_mm - below_top_mm
        if not 0 <= middle <= (self.image.shape[0] - 1) * self.voxel_mm[0]:
            raise ValueError(
                f"shares: {below_top_mm} mm below the top of the brain lies outside the volume"
            )
        brain = self.masks[0, round(middle / _COARSE_MM)]
        if not bool(brain.any()):
            raise ValueError(f"shares: there is no brain {below_top_mm} mm below its top")
        at = brain.nonzero().double().mean(0) * _COARSE_MM
        size = (shape[1], shape[0]) if turned else tuple(shape)
        fov = (fov_mm[1], fov_mm[0]) if turned else tuple(fov_mm)
        y, x = (
            (torch.arange(m, device=device, dtype=torch.float64) - m // 2) * f / m + c
            for m, f, c in zip(size, fov, at, strict=True)
        )
        total = torch.zeros((len(SHARE_NAMES), *size), device=device)
        for i in range(n):
            z = middle + ((i + 0.5) / n - 0.5) * slice_mm
            total += self._split(
                _plane(self.image[None], self.voxel_mm, z, y, x)[0],
                _plane(self.masks, (_COARSE_MM,) * 3, z, y, x) > 0.5,
            )
        total /= n
        return total.transpose(1, 2).contiguous() if turned else total

    def _split(self, v: Any, masks: Any) -> Any:
        import torch

        brain, head, near = masks
        v = v.clamp(min=0)
        wet = ((v - self.fluid) / (self.grey - self.fluid)).clamp(0, 1)
        white = ((v - self.grey) / (1 - self.grey)).clamp(0, 1)
        # Between brain and skull lies fluid, which is dark but not black.
        ring = head & ~brain & near & (v > 0.55 * self.fluid) & (v < 1.5 * self.fluid)
        outer = head & ~brain & ~ring
        fat = ((v - 0.45) / 0.35).clamp(0, 1)
        return torch.stack([
            brain * white,
            brain * torch.where(v < self.grey, wet, 1 - white),
            brain * (1 - wet) + ring,
            outer * fat,
            outer * (1 - fat) * (v / 0.6).clamp(0, 1),
        ]).float()  # fmt: skip


def _plane(volume: Any, voxel: Sequence[float], z: float, y: Any, x: Any) -> Any:
    """``volume`` ``(c, z, y, x)`` at height ``z`` and the points ``y`` by ``x`` (mm), linear, 0 outside."""
    import torch

    at = z / voxel[0]
    low = math.floor(at)
    inside = [i for i in (low, low + 1) if 0 <= i < volume.shape[1]]
    flat = sum(volume[:, i].float() * (1 - abs(at - i)) for i in inside)
    if not inside:
        return volume.new_zeros((volume.shape[0], len(y), len(x)), dtype=torch.float32)
    rows, cols = (
        2 * p / (s * (m - 1)) - 1
        for p, s, m in zip((y, x), voxel[1:], volume.shape[2:], strict=True)
    )
    grid = torch.stack(torch.meshgrid(cols, rows, indexing="xy"), -1).float()
    return torch.nn.functional.grid_sample(flat[None], grid[None], align_corners=True)[0]


def _largest(mask: Any) -> Any:
    from scipy import ndimage

    found, n = ndimage.label(mask)
    if not n:
        raise ValueError("head_from_t1w: no head found; is it a T1-weighted volume with its skull?")
    return found == 1 + int(ndimage.sum(mask, found, range(1, n + 1)).argmax())


def _masks(coarse: Any) -> tuple[Any, Any]:
    """The head and the brain of a volume on 2 mm cells (numpy)."""
    import numpy as np
    from scipy import ndimage as nd

    filled = lambda m: np.stack([nd.binary_fill_holes(s) for s in m])  # noqa: E731
    depth = lambda m: nd.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1, 1:-1]  # noqa: E731
    skin = np.pad(coarse > 0.1 * np.percentile(coarse, 99), 12)
    # Closed by 2 cm: the skull is black, and the scalp alone may be open.
    skin = nd.distance_transform_edt(nd.distance_transform_edt(~skin) < 10) > 10
    head = filled(_largest(nd.binary_opening(skin[12:-12, 12:-12, 12:-12], iterations=2)))
    deep = depth(head)
    if not (deep > 20).any():
        raise ValueError("head_from_t1w: the head is thinner than 8 cm; give the whole head, in mm")
    white = np.median(coarse[deep > 20])
    core = (coarse > 0.55 * white) & (coarse < 1.5 * white) & (deep > 5)
    core = _largest(nd.binary_erosion(core, iterations=2))
    brain = np.pad(nd.binary_dilation(core, iterations=3) & head, 8)
    return head, filled(nd.binary_closing(brain, iterations=7)[8:-8, 8:-8, 8:-8])


def head_from_t1w(
    image: Any, voxel_mm: Sequence[float], *, grey: float = 0.76, fluid: float = 0.40
) -> MeasuredHead:
    """The head of a magnitude ``image`` ``(z, y, x)``: a T1-weighted gradient echo with its scalp, axes running to the vertex, to the
    back and across. ``grey`` and ``fluid`` are the brightness of grey matter and of fluid with white matter at 1; the defaults are
    the medians of eleven people at 3 T (repetition time 9.9 ms, 8 degrees) and depend on the protocol. The masks are found on the
    host with SciPy; the result lies on the device of ``image``."""
    import numpy as np
    import torch
    from scipy import ndimage as nd

    voxel = tuple(float(v) for v in voxel_mm)
    if not isinstance(image, torch.Tensor) or image.ndim != 3 or not image.dtype.is_floating_point:
        raise ValueError("head_from_t1w: image must be a real (z, y, x) tensor")
    if not bool((torch.isfinite(image) & (image >= 0)).all()):
        raise ValueError("head_from_t1w: image must be a finite magnitude, none of it negative")
    if len(voxel) != 3 or not all(math.isfinite(v) and v > 0 for v in voxel):
        raise ValueError(f"head_from_t1w: voxel_mm needs three positive sizes, got {voxel_mm}")
    if not 0 < fluid < grey < 1:
        raise ValueError(f"head_from_t1w: needs 0 < fluid < grey < 1, got {fluid} and {grey}")
    size = [int((n - 1) * v / _COARSE_MM) + 1 for n, v in zip(image.shape, voxel, strict=True)]
    axes = [torch.arange(n, device=image.device, dtype=torch.float64) * _COARSE_MM for n in size]
    coarse = (
        torch.stack([_plane(image[None], voxel, float(z), *axes[1:])[0] for z in axes[0]])
        .cpu()
        .numpy()
    )
    head, brain = _masks(coarse)

    smooth = lambda a: nd.gaussian_filter(a.astype(np.float32), 12)  # noqa: E731
    bright = (coarse >= np.percentile(coarse[brain], 55)) & brain
    weight = smooth(bright)
    shading = smooth(coarse * bright) / np.maximum(weight, 1e-3)
    usual = float(np.median(shading[brain]))
    shading = np.maximum(np.where(weight > 0.02, shading, usual), 0.3 * usual)
    counts, edges = np.histogram(
        (coarse / shading)[nd.binary_erosion(brain, iterations=2)], 200, (0.2, 1.4)
    )
    shading *= edges[int(nd.gaussian_filter1d(counts.astype(float), 2).argmax())]

    near = nd.binary_dilation(brain, iterations=3)
    shade = torch.from_numpy(shading)[None].to(image.device)
    fine = [
        torch.arange(n, device=image.device, dtype=torch.float64) * v
        for n, v in zip(image.shape, voxel, strict=True)
    ]
    # The last fraction of a coarse cell lies outside its grid.
    fine = [f.clamp(max=(n - 1) * _COARSE_MM) for f, n in zip(fine, size, strict=True)]
    flat = torch.stack(
        [
            p / _plane(shade, (_COARSE_MM,) * 3, float(z), *fine[1:])[0]
            for p, z in zip(image.float(), fine[0], strict=True)
        ]
    )
    return MeasuredHead(
        image=flat,
        masks=torch.from_numpy(np.stack([brain, head, near]).astype(np.uint8)).to(image.device),
        voxel_mm=voxel,
        top_mm=float(np.flatnonzero(brain.any((1, 2))).max() * _COARSE_MM),
        grey=float(grey),
        fluid=float(fluid),
    )


def object_from_shares(
    shares: Any,
    *,
    field_t: float,
    fov_mm: tuple[float, float],
    slice_mm: float,
    names: Sequence[str] = SHARE_NAMES,
    oversample: int = 1,
    fat: Sequence[FatLine] | None = None,
    tissue_values: Mapping[str, Mapping[str, float]] | None = None,
) -> Slab:
    """``shares`` ``(class, h, w)`` of the tissues ``names`` as an object with one layer per tissue, each with the T1, T2, density and
    ADC of :func:`~spectramr_io.measured_labels.class_values` at ``field_t``. ``tissue_values`` replaces some of ``t1``, ``t2``, ``pd``,
    ``adc`` of some tissues; ``fat`` splits the fat, with ``fat_spectrum.FAT_TRAIN`` for a train of echoes. The object grid is
    ``oversample`` times the matrix of the scan. Shares of a voxel add up to 1 at most; the rest gives no signal."""
    import torch

    names, given = tuple(names), dict(tissue_values or {})
    if (
        not isinstance(shares, torch.Tensor)
        or shares.ndim != 3
        or shares.shape[0] != len(names)
        or not names
    ):
        raise ValueError(
            f"object_from_shares: shares must be ({len(names)}, h, w), a map for each of {names}"
        )
    if len(set(names)) != len(names) or not set(given) <= set(names):
        raise ValueError(
            "object_from_shares: a name comes twice, or tissue_values has a tissue that is not in names"
        )
    if not bool(((shares >= 0).all(0) & (shares.sum(0) < 1 + 1e-4)).all()):
        raise ValueError("object_from_shares: shares must be >= 0 and add up to 1 at most")
    rows = []
    for name in names:
        extra = given.get(name, {})
        if not set(extra) <= {"t1", "t2", "pd", "adc"}:
            raise ValueError(f"object_from_shares: tissue_values of {name!r} has {sorted(extra)}")
        rows.append({**class_values(name, field_t), **extra})
    shares = shares.float()
    label = torch.where(shares.sum(0) > 0.5, shares.argmax(0) + 1, 0).to(torch.uint8)
    known = all(r["adc"] is not None for r in rows)
    record = {
        "source": "tissue shares of a measured head",
        "simulated": "SIMULATED",
        "assumed": [
            "the split into tissues",
            f"one T1, T2, density and ADC for each tissue at {field_t} T",
        ],
        "tissue_values": {n: dict(v) for n, v in given.items()},
    }
    layers = []
    for name, share, row in zip(names, shares, rows, strict=True):
        full = lambda v, like=share: torch.full_like(like, float(v))  # noqa: E731
        layers.append(
            TissueMaps(
                t1_ms=full(row["t1"]), t2_ms=full(row["t2"]), pd=share * float(row["pd"]) * len(names),
                adc=full(row["adc"] or 0.0), ppm=full(_FAT_PPM if name == "fat" else 0.0), labels=label, lesion=full(0.0),
                adc_known=known, field_t=float(field_t), fov_mm=(float(fov_mm[0]), float(fov_mm[1])), slice_mm=float(slice_mm),
                label_names=("background", *names), record=record, oversample=oversample,
            )
        )  # fmt: skip
    whole = replace(slab(layers), record=record)
    if fat is None:
        return whole
    split = fat_lines(whole, fat)
    return split if isinstance(split, Slab) else slab([split])


def play_shares(seq: Any, maps: Slab, scanner: Any, *, noise_seed: int | None, **play: Any) -> Any:
    """``scanner_twin.play`` of an object of :func:`object_from_shares`: the plays of its tissues, added. The noise and the converter
    come once. ``scan`` takes such an object as it is, for a sequence with one echo per excitation."""
    from spectramr_io.scanner_twin import play as play_slice

    if not isinstance(maps, Slab):
        raise TypeError("play_shares: needs the Slab of object_from_shares; play takes TissueMaps")
    # A Slab is the mean of its layers.
    parts = [
        replace(m, pd=m.pd / len(maps.layers)) for m in maps.layers if bool((m.pd > 0).any())
    ] or [maps.layers[0]]
    return sum_of_plays(play_slice, seq, maps, parts, scanner, noise_seed=noise_seed, **play)
