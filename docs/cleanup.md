# Image clean-up (`spectramr_io.cleanup`)

Corrections applied to a reconstructed image. Every function runs on the device of its tensor, on the
CPU and on CUDA. None is differentiable. None has been validated for clinical use.

```python
import torch
from spectramr_io import cleanup, spatial

mask = spatial.brain_mask(scan, scan_grid)                  # or a mask of the whole head
fixed = cleanup.n4(scan, mask)                              # .image and .field
sharp = cleanup.unring(scan, axes=(0, 1))                   # axial slices of an (X, Y, Z) volume
```

## Bias field correction

`n4(image, mask=None, weights=None, shrink=4, iterations=(50, 50, 50, 50))` is N4 (Tustison et al.,
IEEE TMI 2010), after N3 (Sled et al., IEEE TMI 1998), with the B-spline fit of Lee et al. (IEEE TVCG
1997). `image` is a real magnitude volume `(X, Y, Z)`; the result holds `image / field` and `field`.

- Give a mask of the head. Without one every positive voxel is fitted, background noise included.
- The field has geometric mean 1 over the mask, so the image keeps its intensity scale. ITK's filter
  does not do this.
- The mesh spans the voxel axes; `mesh` sets the intervals of the first level and each level doubles them.
- The histogram is summed in integers, so the field repeats on CUDA.
- `homomorphic` bias correction, elsewhere in the package, divides by a low-pass image and is not this.

Against SimpleITK 2.5's `N4BiasFieldCorrectionImageFilter` (spread of the log error of the field, its
scale being free; lower is better):

| case | no correction | `n4` | SimpleITK |
|---|---|---|---|
| synthetic head, known field, `shrink=2` | 0.192 | 0.016 | 0.018 |
| 3 T head, a known field added, brain voxels | 0.107 | 0.063 | 0.062 |
| 64 mT head, a known field added, brain voxels | 0.145 | 0.104 | 0.135 |

On the two real heads the error includes the field the scan already had, which nobody knows. Dividing
the estimate by the one found on the untouched scan leaves 0.011 (`n4`) and 0.010 (SimpleITK) at 3 T,
and 0.022 and 0.033 at 64 mT. The two filters' fields of the raw 3 T head differ by 0.009.

## Gibbs ringing

`unring(image, axes=, shifts=20, window=(1, 3))` removes truncation ringing by local subvoxel shifts
(Kellner et al., Magn. Reson. Med. 2016). `image` is real or complex; `axes` are the two in-plane axes
of the acquisition, and every other axis is a batch.

**Limits.** The method assumes a Cartesian k-space sampled symmetrically up to where it was cut, with
one voxel per sample, so that the ringing has the period of two voxels.

- **Partial Fourier**: not valid along the phase-encode axis of a partial Fourier scan (zero-filled,
  homodyne or POCS). The ringing there has another period. Lee et al. (Magn. Reson. Med. 2021) extend
  the method to 5/8 to 7/8; that extension is not here.
- **Interpolated images** (zero-filled to a finer matrix, or resampled) are not valid input. Apply it
  before any resampling.
- Ringing along the third axis of a 3-D encoded scan is not handled.

On a phantom drawn eight times finer and cut to 96 x 96 in k-space, the RMS error against the voxel
averages falls from 0.0198 to 0.0089, and the oscillation in a flat part beside an edge from 0.0086 to
0.0016. No acquired k-space has tested it.

## Defacing

`deface(volume, grid, brain=None, margin_mm=5.0, angle_deg=20.0)` clears what lies in front of and below
the brain. A plane whose normal points forward, tilted `angle_deg` downwards, is laid against the brain
mask and moved out by `margin_mm`; every voxel beyond it is set to `fill`. The rule uses the mask and
the patient directions of the grid, with no atlas and no registration. No voxel of the mask is removed.

**This is not a certified anonymisation.** Ears, forehead and scalp stay, and parts of the orbits can
stay where the mask reaches far forward. A header with wrong directions, or a head far from upright,
cuts in the wrong place. Look at every result before it is shared. `volume` may have leading axes
(a series), given one `brain`.

On three real T1 heads (3 T at 1 mm, 3 T defaced once already, 64 mT) eyes, nose and mouth were gone
on the 3 T scan by eye; a bright spot by the orbit stayed on the 64 mT scan.

## Susceptibility distortion (reversed phase-encode pair)

```python
fix = cleanup.estimate_susceptibility(up, down, axis=1)      # up, down: opposite phase encoding
dwi = cleanup.unwarp(series_up, fix.field, axis=1)           # every volume encoded as `up`
```

The model is that of Andersson, Skare and Ashburner (NeuroImage 2003): one field `h` in voxels along
the phase-encode axis with `up(y + h) (1 + h') = down(y - h) (1 - h')`. `h` is a cubic B-spline fitted
on four levels by damped Gauss-Newton steps with a bending penalty (`smooth`). `field` is the
off-resonance in Hz times the total readout time in seconds, with the sign of `up`'s encoding.

It is not FSL `topup`: there is no head motion between the two images (register them first), one field
for one pair, and the images must have one contrast and scale. Where neither has signal the field is
extrapolated, and where signal piled up in one image cannot be recovered from the other.

On a synthetic head of 64 x 80 x 40 with shifts of up to 5 voxels, the RMS field error in the brain is
0.11 voxels (1.53 uncorrected), also with noise of 2 % of the signal, and the image error falls from
0.055 to 0.009. **No acquired pair has tested it.** A volume of this size takes about 15 s on one CPU
core.

## Motion and eddy currents in a diffusion series

`correct_diffusion(series, grid, bvals, bvecs, reference=None, kind="affine")` registers each volume of
`(N, X, Y, Z)` to a b = 0 volume by mutual information (`spatial.register`), resamples it once, and turns
its gradient direction by the rotation of the transform (Leemans and Jones, Magn. Reson. Med. 2009).
`kind="rigid"` corrects motion only. Points within 12 mm of a face of the scan are left out of the
comparison (`Level.margin_mm`).

`bvecs` are LPS directions. FSL's files hold voxel axes, with x negated when the affine's determinant is
positive: undo that sign, multiply by the unit columns of the RAS affine, and negate x and y.

**This is not FSL `eddy`.** `eddy` (Andersson and Sotiropoulos, NeuroImage 2016) predicts each volume
with a Gaussian process, models the eddy field to higher order, and handles motion between slices,
outlier slices and the susceptibility field. Here each volume gets one affine; intensities are not
scaled by its Jacobian, and high b-values, which carry little to register on, are less reliable.
An eddy-current shear also looks partly like a rotation (half its angle), which turns the direction
though the head did not move: a shear of 0.02 gives about 0.6 degrees.

On a synthetic series moved and stretched by known transforms the error is 0.33 mm at 70 mm from the
centre and the directions are within 0.04 degrees (4.9 uncorrected). On a real 3 T series (three
b = 700 volumes) a rigid move added to the data was recovered to 0.3 mm; its true motion is unknown.
