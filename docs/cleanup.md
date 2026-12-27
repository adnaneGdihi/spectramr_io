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
