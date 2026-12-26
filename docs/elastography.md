# MR elastography

`spectramr_io.elastography`, torch on the device of the input (CPU or CUDA).

1. `wave_harmonic(phase, mask=None)` takes wave images `(T, *spatial)` in radians at `T >= 3` offsets
   evenly spaced over one period, unwraps each offset with `unwrap_quality` (2-D or 3-D) and then
   across offsets, and returns the complex first harmonic. The phase may change by less than half a
   turn from one offset to the next.
2. `curl(field, voxel)` (all three displacement components, 3-D) or `highpass(field, voxel, cutoff)`
   removes compression waves and drift.
3. `invert(displacement, voxel, frequency=...)` solves `-density omega^2 u = G laplacian(u)` for the
   complex `G` by least squares over `average` voxels per axis: the direct inversion of Oliphant et
   al. (Magn Reson Med 45:299, 2001) and Manduca et al. (Med Image Anal 5:237, 2001). Derivatives are
   fourth-order differences after a Gaussian of `smooth` voxels, which both sides see alike. It
   returns storage and loss modulus, magnitude, angle, wave speed and the relative misfit.

The equation assumes a locally uniform, isotropic, incompressible medium: values at interfaces are
wrong over about the filter width, and waveguides and boundaries bias thin organs. Noise pulls
`|G|` **down**. Median relative error of `|G|` on a plane wave at 60 Hz, 2 mm voxels, complex noise of
the given fraction of the wave amplitude:

| G (Pa) | noise | smooth 0 | smooth 1 | smooth 1.5 |
|---|---|---|---|---|
| 3000 | 0.05 | 0.88 | 0.012 | 0.004 |
| 3000 | 0.10 | 0.95 | 0.042 | 0.007 |
| 8000 | 0.05 | 0.98 | 0.074 | 0.011 |
| 8000 | 0.10 | 0.99 | 0.24 | 0.030 |

Stiffer tissue (longer waves) needs more smoothing. Without noise the error is below 0.1 %. Checked
on plane waves only, not on a finite-element or real elastography data set. No multifrequency
combination and no nonlinear inversion. For temperature maps see `thermometry` and
`prf_temperature` in `docs/solvers.md`.
