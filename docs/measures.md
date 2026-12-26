# Measurements from label maps and velocities (`spectramr_io.measures`)

Organ size and shape, ventricular function, segmental wall thickness and vessel flow. The **labels
are an input**: there is no segmenter here. Affines are those of a NIfTI header (voxel index to RAS
mm). Tensors may be on CPU or CUDA; results are numbers on the host.

**Research calculations, not clinical measurements.** Every check is against analytic shapes; no real
scan and no reference software for cardiac analysis has been compared.

## Organs

`organ_measures(labels, affine)` gives, per label of a `(X, Y, Z)` map: voxel count and volume,
surface area, centroid, widths along the RAS axes and along the principal axes of the voxel cloud.
Oblique and anisotropic affines are handled. A width is that of the union of voxels, up to a voxel
diagonal more than the shape inside.

The surface comes from Crofton's formula: crossings counted along the 13 lattice directions to the
neighbours, each weighted by the share of the sphere nearest to it. Measured on voxelised shapes:

| voxels (mm) | sphere | box, faces along the voxel axes | rotated box |
|---|---|---|---|
| 1 x 1 x 1 | +0.5 % | -9 % | -1 % |
| 0.8 x 1 x 2.5, oblique grid | -0.1 % | +0.5 % | -3 % |
| 1 x 1 x 5 | +0.9 % | -20 % | -5 % |

So it suits curved organs; it is poor for flat faces on thick slices.

## Ventricles

`ventricle_function(labels, affine, blood=, myocardium=, heart_rate_bpm=)` takes a `(X, Y, Z, T)`
short-axis stack: volume per frame by summation of disks, end diastole and end systole as the largest
and smallest volume, stroke volume, ejection fraction, cardiac output with a heart rate, and mass at
both ends with a density of 1.05 g/ml. Call it once per ventricle. Which voxels belong to the blood
pool, the papillary muscles and the most basal slice is decided by the labels.

## Wall thickness

`wall_thickness(labels, affine, blood=, myocardium=, right_blood=, base=)` takes one frame and gives
segments 1 to 16 of the American Heart Association model (names in `SEGMENTS`; the apical cap, 17,
is not defined on short-axis slices). The slices with both cavity and wall are split into basal, mid
and apical thirds. The septum faces the right ventricle; the order of the segments follows from the
direction base to apex, which `base="first"|"last"` states. In each sector the thickness is the
difference of the radii of two circular sectors with the areas of the cavity and of cavity plus wall,
about the cavity's centre. It is not measured perpendicular to the wall, and a basal slice whose wall
does not surround the cavity is not detected: leave it out of the labels.

## Vessel flow

`vessel_flow_measures(velocity_cm_s, mask, pixel_area_mm2=, period_ms=)` takes through-plane
velocities `(T, H, W)` in cm/s over one beat, as `phase_contrast.reconstruct_velocity(...)[:, axis]`
gives them, and the lumen mask (fixed or per frame). It returns flow per frame (ml/s), mean and peak
velocity, area, forward, backward and net volume per beat, output per minute and regurgitant
fraction. Velocities are taken as they are: unwrap aliasing and remove background phase first
(`pc_unwrap`, `pc_background`).

## References

- J. Ohser and F. Muecklich, Statistical Analysis of Microstructures in Materials Science, 2000.
- M. D. Cerqueira et al., "Standardized myocardial segmentation and nomenclature for tomographic
  imaging of the heart", Circulation 105, 2002.
- J. Schulz-Menger et al., "Standardized image interpretation and post-processing in
  cardiovascular magnetic resonance", J. Cardiovasc. Magn. Reson. 15, 2013.
