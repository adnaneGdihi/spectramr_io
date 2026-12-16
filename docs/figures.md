# Figures

Every figure is rendered from a Shepp-Logan phantom by `docs/figures/make_figures.py`, which calls
`spectramr_io` itself: no figure is drawn by hand. Regenerate them with a `parity` build:

```bash
make develop && python docs/figures/make_figures.py
```

The seed is fixed, so a re-run reproduces the files up to the documented ulp differences.

## Overview

One phantom through masking, degradation and resampling.

![Overview mosaic](figures/overview.png)

## Masks

Cartesian line masks at accelerations 2, 4 and 8: the mask, the masked k-space and the
zero-filled reconstruction. Families are described in
[masks, normalization and coils](masks-normalization-coils.md).

![Line masks](figures/masks.png)

## Degradations

Image-domain degradations at rising severity `theta`. The ops are those of the degradation
table ([degradations](degradations.md)).

![Image-domain degradations](figures/degradations_image.png)

k-space degradations act before the inverse transform, so each panel pair shows the corrupted
k-space and the image it produces.

![k-space degradations](figures/degradations_kspace.png)

## Sliding windows

The window placement, the Gaussian weight and the first windows of a 96x96 tiling with overlap
0.5 ([loader](loader.md)).

![Sliding windows](figures/windows.png)

## Resampling

The same phantom resampled to 48x48 with each interpolation mode ([kernels](kernels.md)).

![Resampling](figures/resample.png)
