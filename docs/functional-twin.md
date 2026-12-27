# Functional twin: BOLD experiments

A repeated echo-planar (or, slowly, gradient-echo) scan of a simulated brain that activates, with the
true activation beside the k-space series. The result is SIMULATED data and supports no statement
about a real scanner or brain. **Every size below is an ASSUMPTION**: none is a measurement, and no
source was read for it.

```python
from spectramr_io import patient_twin as pt
from spectramr_io.functional_nuisance import Nuisance
from spectramr_io.functional_paradigm import blocks
from spectramr_io.functional_regions import FunctionalSpec
from spectramr_io.functional_series import FunctionalProtocol, functional_series
from spectramr_io.patient_volume import render_volume
from spectramr_io.scanner_twin import ScannerCondition

patient = pt.PatientSpec("brain", "healthy", seed=3)
maps = render_volume(patient, matrix=64, fov_mm=224, slices=4, slice_mm=5.0, field_t=3.0, device="cuda")
spec = FunctionalSpec(blocks(on_s=20, off_s=20, count=5), seed=1)
run = functional_series(maps, ScannerCondition(3.0, coil_seed=1), FunctionalProtocol(100, tr_s=2.0),
                        spec, noise_seed=1, nuisance=Nuisance.typical(seed=1))
images, truth, regressors = run.magnitude(), run.activation, run.design
```

## Signal model

Neural activity (events, or resting fluctuations) is convolved with a double-gamma response, which
sustained activity drives to 1. A region's R2* falls by `amplitude_per_s * field / 3` times that
response (default 0.8 1/s at 3 T, an ASSUMPTION), so the signal at echo time `TE` changes by about
`TE * dR2*`: 2.8 % at the default 35 ms. The played sequence carries the rest of the physics.

| Part | Default (ASSUMPTION) |
|---|---|
| R2' of tissue (`functional_tissue.R2_PRIME_3T`, 1/s at 3 T, linear in field) | cortical grey 4, deep grey 7, cerebellum 4, white 3, CSF 0.2, others 3 |
| Response (`functional_paradigm.HRF`) | delays 6 s and 16 s, dispersions 1 s, undershoot 1/6, 10 % spread between patients and regions |
| Regions (`functional_regions`) | 3 irregular discs of radius 10 mm in cortical grey matter, one slice each, never in a lesion |
| Resting state (`Rest`) | 2 networks of 2 regions, 0.01 to 0.1 Hz, correlation 0.7 |
| Breathing and cardiac R2* share (`functional_layout.PHYSIO_WEIGHT`) | grey 1, white 0.4, CSF 1.5 |
| `Nuisance.typical` | gain drift 1 %, frequency drift 3 Hz, breathing 0.15 1/s and 1 Hz, cardiac 0.1 1/s and 0.2 Hz |
| `HeadMotion` | walk 0.05 mm and degrees per volume, jerks of 1 mm and degree in 2 % of volumes, poses rounded to 0.1 |

`Nuisance()` has everything off. Thermal noise is `noise_seed`. Geometric distortion is the
scanner's `b0_hz` (`patient_susceptibility.volume_b0`), dropout its `b0_spread_hz`
(`intravoxel_spread`), Nyquist ghosts its `errors` (`gradient_delay_us`, `eddy`).

`t2_prime_map` is also the `t2_prime_ms` of any `scanner_twin.play`. Tissue has no R2' unless it is
given one, so plays without it are unchanged.

## Time series without a simulation per volume

`K(t, s) = K0(s) + sum_q sum_{m=1}^{M} (c_q(t) s)^m / m! K_q(s)`: `K0` is the play of the slice,
`K_q` that of region `q` alone, `c_q(t)` the fall of R2* during the readout and `s` the sample time
after the excitation. This is `1 + Q` plays per slice (plus one for breathing or cardiac R2*) and per
distinct head pose. The part of a region's signal left out is at most `x^(M+1) / (M+1)! e^x` with
`x = max |c_q s|`; `record["taylor_bound"]` holds it (`order=M`, default 2, about 4e-5). The physiology
outside the regions is taken to first order. A test compares a volume with the full simulation.

On a Tesla V100, 4 slices of 64 x 64 with 4 coils: about 0.3 s for a run of 100 or 200 volumes with a
still head; with `Nuisance.typical` (60 distinct poses in 100 volumes) 27 s, 0.27 s per volume.
Motion costs one set of plays per pose: round poses coarser (`step_mm`, `step_deg`) to pay less.

`method="shared"` plays the slice, its regions and up to 16 poses at once (`functional_play`). The states
of a slice do not depend on its proton density, so its weighted copies share them, the fit and the
transform; the poses are copies of the sequence 60 s apart, so that each starts from equilibrium to
within 1e-6. It agrees with the full engine within 1e-4 of the largest sample (tested on two slices with
off-resonance, a gradient delay and four poses), not to the bit with `"tissues"`, which stays the default.

## Result (`FunctionalSeries`)

`kspace` `(volume, slice, coil, ny, nx)` centred; `magnitude()` its root-sum-of-squares images;
`activation`, `amplitude_per_s`, `region_fraction` on the image grid at the pose of the first volume;
`courses` `(volume, slice, region)` fall of R2* at each slice's echo; `design`
`(volume, slice, condition or network)`; `slice_times_s`; `motion` `(volume, 3)`; `b0_shift_hz`
`(volume, slice)`; `record`.

## Limits

- R2* only: no change of blood flow or volume and its T1 effect, no spin-echo BOLD.
- Single echo. 2-D slices, so head motion is in the plane only, constant within a volume, without
  spin history; the field and coils stay with the scanner.
- One R2* per region and readout. No `Slab`, flowing blood or digitiser.
- The sequences sample the full matrix: no partial Fourier or parallel-imaging acceleration.
- `activation` marks voxels more than half active. The cortex is thin, so at 3.5 mm voxels few pass:
  use `region_fraction` for partial volumes.
