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

## A scan of a wave in a patient (`elastic_wave`)

```python
from spectramr_io.elastic_wave import MotionEncoding, acquire_elastography, shear_wave, stiffness_map
wave = shear_wave(maps, frequency=60, amplitude_um=20, driver="all")          # wave.storage, wave.loss: the truth in Pa
scan = acquire_elastography(seq, maps, scanner, wave, matrix=(96, 96), noise_seed=1, encoding=MotionEncoding(30, 1))
stiffness_map(scan)["storage"]
```

SIMULATED. `shear_wave` solves `-rho omega^2 u = div(G grad u)` in one slice for a displacement along the slice axis, directly and in complex128; the rim of the object is shaken (`driver`: `all`, `back`, `front`,
`right`) and is free elsewhere. `acquire_elastography` lays the phase of a sinusoidal gradient, `2 pi gamma int g u dt` in closed form, on the signal of a gradient echo, with both signs at each offset. The offsets are played as
one array of coils (`many_fields.play_factors`), so a scan costs one play. `stiffness_map` is the chain above.

| Check | Result |
|---|---|
| wave between a driven and a free edge, closed form | within 0.2 % of the drive |
| a head of one modulus, 3.5 mm voxels, noise, five voxels from its edge | storage within 3 %, loss within 5 % |
| a head of measured moduli, 2.3 mm voxels | white matter 4 to 9 % low; a tumour 0 to 10 % below the truth averaged over the 5 voxels of the inversion, and up to 26 % below the value of its own tissue; the median of all brain tissue 14 % low, for much of the cortex lies beside fluid |

Moduli (`tissue_stiffness`): grey and white matter at 40 to 90 Hz and glioblastoma at 50 Hz (doi:10.1063/5.0277950), spleen (doi:10.1007/s00247-024-06107-z), breast (doi:10.12659/msm.952112). **Liver, muscle,
kidney, adrenal, pancreas, stroke, breast cancer, the lesions of an abdomen, discs, fluid and bone are assumptions**, as is the growth with the square root of the frequency outside the brain. `stiffness={"liver": (2100, 500)}` replaces one.
A tissue without a modulus, a brain outside 40 to 90 Hz, a grid too coarse for the wave and an echo time too short for the gradients are refused.
Not modelled: motion in the slice, compression waves, waves across the slice, slip between tissues, fibres, loss of signal within a cell.
