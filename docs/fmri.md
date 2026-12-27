# Analysis of functional series (`spectramr_io.fmri`)

Slice timing, a first-level general linear model and quality measures. A series is a floating-point
tensor `(..., T)`, time last as NIfTI stores it; every function runs on the tensor's device (CPU or
CUDA). Research calculations, **not a clinical tool**.

```python
from spectramr_io import fmri, read_nifti
from spectramr_io.functional_paradigm import blocks

data, meta = read_nifti("run.nii.gz")                     # (x, y, z, T)
series = torch.from_numpy(data).float().to("cuda")
times = fmri.slice_times_from_header(meta, series.shape)  # or your own, in seconds
tr = 2.0
series = fmri.correct_slice_timing(series, times, tr, slice_axis=2, reference_s=tr / 2)
volume_times = np.arange(series.shape[-1]) * tr + tr / 2  # on the clock of the events
design = fmri.design_matrix({"task": blocks(on_s=20, off_s=20, count=5)}, volume_times)
fit = fmri.fit_glm(series, design, mask=brain)
task = fit.contrast({"task": 1})                          # effect, variance, t, z, p
found = fmri.fdr_threshold(task.p, 0.05, mask=brain)
```

## Slice timing

`slice_times_from_header` reads `slice_code`, `slice_duration`, `slice_start`, `slice_end`,
`dim_info` and the time unit of a NIfTI header. It raises when the order, the duration or the unit
is missing, when `dim_info` names no slice axis and none is passed, and when `slice_start..slice_end`
leaves slices out (both 0 is read as unset). Pass the times yourself then, for example from a BIDS
`SliceTiming` field.

`correct_slice_timing` shifts each voxel's course by `(reference - slice time) / TR` volumes with a
Fourier phase ramp, after mirroring the course at both ends. It assumes a course below the Nyquist
frequency of the volume rate; the first and last few volumes are the least accurate (test: two
sinusoids of 100 +/- 1.5, error below 0.02 away from the ends, below 0.3 at them).

## First-level model

`design_matrix` convolves each condition's `functional_paradigm.Events` with the haemodynamic
response of the functional twin (`hrf_kernel`, the one owner), adds the confounds you give
(centred), discrete cosines of periods of at least `high_pass_s` (default 128 s) and a constant.

`fit_glm(noise="ar1")` (default) estimates one AR(1) coefficient per voxel from the least-squares
residuals: the coefficient under which the expected lag 1 over lag 0 product of the residuals equals
the observed one. This is the bias correction of Worsley et al. (2002) with the whole AR(1)
covariance rather than its first lag. The model is whitened with it and fitted again. No spatial
smoothing of the coefficient, one pass, no higher orders. `noise="ols"` skips it.

`contrast` returns the effect, its variance, `t` with `T - P` degrees of freedom, the two-sided `p`
and the `z` of the same tail. `fdr_threshold` is Benjamini-Hochberg, `bonferroni_threshold` the
family-wise bound; both take the tested voxels as `mask`. There is no cluster or random-field
correction and no F contrast.

False positive rate at `p < 0.05` on simulated null AR(1) noise, 40000 voxels, TR 2 s, the design
of the tests (two conditions, cosine drift at 128 s):

| volumes | rho 0 | rho 0.2 | rho 0.4 | rho 0.6 |
|---|---|---|---|---|
| 100 | 0.053 | 0.055 | 0.058 | 0.063 |
| 200 | 0.051 | 0.052 | 0.053 | 0.056 |
| 400 | 0.050 | 0.051 | 0.051 | 0.053 |

The excess over 0.05 comes from the noise of a per-voxel coefficient: be wary of short series.
Ordinary least squares on 200 volumes at rho 0.4 gives 0.18. Real fMRI noise is not exactly AR(1),
and no real series has been tested.

On a functional-twin series (32 x 32, 48 volumes, a square region of 64 voxels, 3 % true change) FDR
at 0.05 found all 64 voxels and 1 % of the others, and the median change inside was 2.8 %. A thin
region, such as the cortex alone, reads lower: the point spread of the readout moves part of its
change into the neighbours.

## Quality measures

- `tsnr`: temporal mean over standard deviation (drift included).
- `framewise_displacement`, `dvars`: Power et al. (2012); the unit of the rotations is an argument.
- `percent_signal_change`; `seed_correlation` (Pearson, after confounds).

## Not included

Motion correction of a series: `spatial.register` of each volume to a reference is the intended
route and comes after that package is merged. No smoothing, normalisation to a template, or
group-level model.

## References

- K. J. Worsley et al., "A general statistical analysis for fMRI data", NeuroImage 15, 2002.
- Y. Benjamini and Y. Hochberg, J. R. Stat. Soc. B 57, 1995.
- J. D. Power et al., "Spurious but systematic correlations in functional connectivity MRI networks
  arise from subject motion", NeuroImage 59, 2012.
- NIfTI-1 specification, `nifti1.h` (`slice_code`, `slice_start`, `slice_duration`).
