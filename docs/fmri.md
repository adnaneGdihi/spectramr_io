# Analysis of functional series (`spectramr_io.fmri`)

Head motion, slice timing, smoothing, a first-level and a group model, and quality measures. A series is a floating-point
tensor `(..., T)`, time last as NIfTI stores it; every function runs on the tensor's device (CPU or
CUDA). Research calculations, **not a clinical tool**.

```python
from spectramr_io import fmri, read_nifti, spatial
from spectramr_io.functional_paradigm import blocks

data, meta = read_nifti("run.nii.gz")                     # (x, y, z, T)
series = torch.from_numpy(data).float().to("cuda")
times = fmri.slice_times_from_header(meta, series.shape)  # or your own, in seconds
tr = 2.0
series = fmri.correct_slice_timing(series, times, tr, slice_axis=2, reference_s=tr / 2)
volume_times = np.arange(series.shape[-1]) * tr + tr / 2  # on the clock of the events
moved = fmri.correct_motion(series, spatial.Grid.from_affine(meta["affine"], series.shape))
displaced = fmri.framewise_displacement(moved.parameters, angles="rad")
task = {"task": blocks(on_s=20, off_s=20, count=5)}
design = fmri.design_matrix(task, volume_times, confounds=moved.parameters.cpu())
fit = fmri.fit_glm(moved.series, design, mask=brain & moved.covered)
task = fit.contrast({"task": 1})                          # effect, variance, t, z, p
found = fmri.fdr_threshold(task.p, 0.05, mask=brain)
```

## Head motion

`correct_motion` lays every volume over a reference volume (the middle one by default) with
`spatial.register`, rigid, by their correlation. Points within
12 mm of a face of the scan are left out of the comparison (`Level.margin_mm`). The fits run outwards from the reference and each
starts from its neighbour's result. It returns the resampled series, the matrices from reference to
volume (LPS), their six parameters in the order `framewise_displacement` takes, and `covered`: the
voxels every volume holds. Voxels outside it were filled with 0 at some time and must be left out.

The parameters are the displacement of the centre of the field of view (mm, LPS) and the rotation
vector (rad). They are not in the axes, the order or the sign of FSL or SPM.

Test on one real head (T1-weighted, 1 mm, moved and then cropped in k-space to 3.4 x 3.4 x 4 mm,
white noise added), four volumes per row, error on a sphere of 70 mm radius:

| motion (mm) | noise | largest error (mm) |
|---|---|---|
| 0.5 | 2 % | 0.03 |
| 0.5 | 5 % | 0.06 |
| 2.5 | 2 % | 0.08 |
| 2.5 | 5 % | 0.10 |
| 7.5 | 2 % | 0.04 |
| 7.5 | 5 % | 0.04 |

It takes about 1.5 s a volume (64 x 64 x 36) on one CPU thread. Motion within a volume, changes of
the susceptibility distortion with the head's position and spin-history effects are not corrected.
On a simulated 60-volume task
series with up to 0.5 mm of displacement per volume, the median tSNR rose from 50 to 66 and FDR at
0.05 found 99.6 % of the active region instead of 94 % (outside it: 0.6 % instead of 0.1 %). No real
functional series with known motion has been tested.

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
and the `z` of the same tail. `f_contrast` tests several contrasts together, with the upper tail of
`F` and its `z`. `fdr_threshold` is Benjamini-Hochberg, `bonferroni_threshold` the
family-wise bound; both take the tested voxels as `mask`. There is no random-field
correction; for clusters over a group see the sign-flip test below.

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

## Smoothing

`smooth(x, grid, fwhm_mm, mask=...)` is a Gaussian of that full width at half maximum, for a series
or one map. With a mask each voxel is the weighted mean of the voxels inside it alone, so nothing
from outside leaks in and the edge is not dimmed; outside becomes 0.

## Group model

```python
# effects, variances: (X, Y, Z, subjects), first-level contrasts resampled to one template
group = fmri.fit_group(effects, variances, mask=brain)
result = group.contrast({"mean": 1})
test = fmri.sign_flip_test(effects, mask=brain, cluster_t=3.1, permutations=5000)
```

Bring the subjects to one grid first, with `spatial.register`, `spatial.register_deformable` and
`spatial.resample_to`.

`fit_group` weights each subject by one over its own first-level variance plus a between-subject
variance per voxel (Paule-Mandel). `t` has subjects minus columns degrees of freedom. Pass a
`design` for groups or covariates. A voxel where any subject has no effect or no variance is left at
0, `p` one. Without `variances` it is the ordinary least-squares model.

Simulated subjects, 40000 voxels, first-level variance 0.2 to 1 and six times that in every third
subject, share of voxels with `p < 0.05`; the true effect is 0.9:

| subjects | between-subject SD | no effect: mixed | least squares | effect: mixed | least squares |
|---|---|---|---|---|---|
| 8 | 0 | 0.012 | 0.038 | 0.60 | 0.45 |
| 8 | 0.5 | 0.029 | 0.041 | 0.50 | 0.39 |
| 8 | 3 | 0.056 | 0.053 | 0.11 | 0.11 |
| 14 | 0.5 | 0.045 | 0.046 | 0.82 | 0.64 |
| 30 | 0.5 | 0.049 | 0.049 | 0.99 | 0.93 |

The mixed model finds fewer false positives than asked for where subjects hardly differ. These
runs used the true first-level variances; an estimate from a short run is less certain.

`sign_flip_test` tests a group mean without a noise model, assuming errors symmetric about it. It
returns family-wise p values, two-sided, per voxel and per cluster of face neighbours beyond
`cluster_t`. Choose that threshold before looking at the data. Few subjects limit it: `n` subjects
have `2^(n-1)` sign choices, so five cannot go below 0.0625. In 300 null studies of 12 subjects with
smooth noise, a level of 0.05 named a voxel in 4.3 % and a cluster in 4.3 %. 5000 permutations of
20 subjects over 59000 voxels take about 8 s on one CPU thread, 75 s with clusters.

No real group of subjects has been tested.

## Quality measures

- `tsnr`: temporal mean over standard deviation (drift included).
- `framewise_displacement`, `dvars`: Power et al. (2012); the unit of the rotations is an argument.
- `percent_signal_change`; `seed_correlation` (Pearson, after confounds).

## Not included

No random-field theory, threshold-free cluster enhancement, permutation test of designs other than one
group mean, or combination of several runs of one subject.

## References

- K. J. Worsley et al., "A general statistical analysis for fMRI data", NeuroImage 15, 2002.
- Y. Benjamini and Y. Hochberg, J. R. Stat. Soc. B 57, 1995.
- R. C. Paule and J. Mandel, J. Res. Natl. Bur. Stand. 87, 1982.
- G. Knapp and J. Hartung, Stat. Med. 22, 2003.
- T. E. Nichols and A. P. Holmes, "Nonparametric permutation tests for functional neuroimaging",
  Hum. Brain Mapp. 15, 2002.
- J. D. Power et al., "Spurious but systematic correlations in functional connectivity MRI networks
  arise from subject motion", NeuroImage 59, 2012.
- NIfTI-1 specification, `nifti1.h` (`slice_code`, `slice_start`, `slice_duration`).
