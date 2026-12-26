# Diffusion beyond the tensor

`spectramr_io.diffusion`. One torch implementation on the device of the series (CPU or CUDA),
float64 inside. A series is `(E, *spatial)`; `bvals` in s/mm^2, `bvecs (E, 3)` unit vectors.

**Frame.** Kurtosis, CSD and NODDI return directions and tensors in whatever frame the `bvecs` are
in. Tracking requires LPS patient axes, the frame of `spatial.Grid` and the one DICOM stores gradient
directions in. FSL `bvecs` run along the voxel axes, with the first
component negated when the affine has a positive determinant: convert them with
`fsl_to_lps(bvecs, grid)` (`lps_to_fsl` is the inverse). The diffusion tensor alone is `solvers.solve("dti_wls", ...)`.

## Kurtosis

`kurtosis(signal, bvals, bvecs)` fits `ln S = ln S0 - b D(n) + b^2/6 MD^2 W(n)` (Jensen et al.,
Magn Reson Med 53:1432, 2005) by weighted linear least squares, the weights the squared fitted
signal (Veraart et al., NeuroImage 81:335, 2013). It needs `b = 0`, two nonzero shells and 15
directions. `mk` is the mean of `K(n) = MD^2 W(n) / D(n)^2` over 512 directions, `rk` over the
circle across the principal eigenvector, `ak` along it. `fa`, `md`, `ad`, `rd` and `tensor` (order
xx yy zz xy xz yz, as `dti_wls`) come from the same fit.

Limits: no positivity constraint on `K`, no Rician bias correction, no outlier rejection. Noise at
high `b` biases `K`; a voxel with a non-positive-definite tensor or a floored sample is NaN.
Checked on the model's own signals and on two Gaussian pools against `3 var(D) / mean(D)^2`; not on
a real multi-shell scan.

## Constrained spherical deconvolution

`response = fibre_response(signal, bvals, bvecs, mask=None)`, then `csd(signal, bvals, bvecs,
response)` gives the fibre orientation distribution as even spherical harmonic coefficients (order
of `diffusion.sphere.degrees_orders`), and `peaks(fod)` its maxima as `(count, 3, *spatial)`
vectors (direction times amplitude). The method is Tournier, Calamante and Connelly (NeuroImage
35:1459, 2007): a single-fibre response in zonal harmonics, and least squares with a penalty on the
amplitudes below 0.1 times the mean of an unconstrained degree-4 estimate, on 300 directions,
iterated. One shell plus `b = 0` volumes. The basis is this package's own; coefficients are not
interchangeable with other software without converting.

Without a mask the response comes from the voxels of highest anisotropy, which assumes they hold one
fibre population. Measured on two equal planted fibres (Gaussian compartments, 64 directions,
b = 3000, SNR 40): mean peak error 1.9 degrees at a 90 degree crossing and 2.5 at 60 degrees, worst
6. Crossings much below 45 degrees are not separated, and nothing was run on a real scan.

## Streamlines

`track(peaks, seeds, grid)` is deterministic: at each step it takes, at the eight voxels around the
point, the peak closest to the current direction, weighted trilinearly. `track_fod(fod, seeds, grid,
seed=...)` is probabilistic: the direction of each step is drawn in proportion to the orientation
distribution inside the turning cone (as iFOD1, Tournier et al., Proc. ISMRM 2010, p. 1670), from
724 directions. Both walk both ways from each seed with Euler steps and stop outside the volume or
`mask`, past `max_angle`, below `cutoff` or at `max_length`; `min_length` drops short lines. The
same seed gives the same streamlines on one device. `write_tck(path, points, lengths, grid)` writes
an MRtrix `.tck` in scanner RAS millimetres, which nibabel reads.

Seeds and returned points are voxel indices of `grid`; peaks and distributions are in LPS, and each
step is converted to voxel indices by the grid, so oblique and flipped volumes need nothing more.
No anatomical constraints, filtering of streamlines,
higher-order integration or `.trk` output.

## NODDI

`noddi(signal, bvals, bvecs)` fits the model of Zhang et al. (NeuroImage 61:1000, 2012): sticks
(intrinsic diffusivity 1.7e-3 mm^2/s) with a Watson orientation distribution, an extracellular
tensor with tortuosity, and free water (3.0e-3). It returns `vic`, `odi`, `kappa`, `viso`, `s0`,
`direction` and `residual`, and needs `b = 0` volumes and two shells. The direction is the principal
eigenvector of the tensor of the lowest shell; `vic` and `kappa` come from a grid search with three
refinements, `viso` in closed form for each candidate. No Rician correction, no ex vivo
compartment, one fibre population.

Mean absolute errors over 60 voxels of numerically integrated signals (6 `b = 0`, 45 directions at
b = 700 and 2000), with Rician noise:

| SNR at b = 0 | vic | ODI | viso |
|---|---|---|---|
| noiseless | 0.0003 | 0.0003 | 0.0002 |
| 40 | 0.020 | 0.030 | 0.021 |
| 20 | 0.047 | 0.055 | 0.045 |

Single voxels err by up to 0.27 at SNR 20, and noise biases `vic` and ODI upward by about 0.02. These
are errors against the model's own assumptions, not against tissue; not compared with the authors'
toolbox or run on a real scan.
