# Functional twin: BOLD experiments

A repeated echo-planar (or, slowly, gradient-echo) scan of a simulated brain that activates, with the
true activation beside the k-space series. The result is SIMULATED data and supports no statement
about a real scanner or brain. **Every default below is an ASSUMPTION**; measured sizes are options, under
[Published sizes](#published-sizes).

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
| R2' of tissue without a measured T2* (`tissue_dephasing.R2_PRIME_3T`, 1/s at 3 T, linear in field) | cerebellum 4, CSF 0.2, others 3; cortex, white matter and deep grey: [T2*](#t2-of-tissue) |
| Response (`functional_paradigm.HRF`) | delays 6 s and 16 s, dispersions 1 s, undershoot 1/6, 10 % spread of each delay between regions |
| Regions (`functional_regions`) | 3 irregular discs of radius 10 mm in cortical grey matter, one slice each, never in a lesion; or [networks](#networks-along-the-cortex) |
| Resting state (`Rest`) | 2 networks of 2 regions, 0.01 to 0.1 Hz, correlation 0.7 |
| Breathing and cardiac R2* share (`functional_layout.PHYSIO_WEIGHT`) | grey 1, white 0.4, CSF 1.5 |
| `Nuisance.typical` | gain drift 1 %, frequency drift 3 Hz, breathing 0.15 1/s and 1 Hz, cardiac 0.1 1/s and 0.2 Hz |
| `HeadMotion` | walk 0.05 mm and degrees per volume, jerks of 1 mm and degree in 2 % of volumes, poses rounded to 0.1 |

`Nuisance()` has everything off. Thermal noise is `noise_seed`. Geometric distortion is the
scanner's `b0_hz` (`patient_susceptibility.volume_b0`), dropout its `b0_spread_hz`
(`intravoxel_spread`), Nyquist ghosts its `errors` (`gradient_delay_us`, `eddy`).

`t2_prime_map` is also the `t2_prime_ms` of any `scanner_twin.play`. Tissue has no R2' unless it is
given one, so plays without it are unchanged.

## Published sizes

`functional_values` tabulates what was measured from 0.5 to 7 T, each row with its field, voxel, echo time and
DOI (`published_table()`). `value(quantity, field_t)` says `measured`, `interpolated` (linear in the field,
relaxation as a rate) or `extrapolated`; below 0.5 T and above 7 T nothing was measured and it raises.

| | 0.55 T | 1.5 T | 3 T | 7 T | Source |
|---|---|---|---|---|---|
| Fall of R2* in a task, 1/s | 0.26 | 0.51 | 0.98 | 2.55 | 10.1002/mrm.28657; 10.1016/j.neuroimage.2009.05.015 |
| T2* grey / white / deep grey, ms | 86 / 72 / 71 (extrapolated) | 89 / 72 / 59 | 60 / 55 / 46 | 33 / 29 / 23 | 10.1148/radiol.2019190452; 10.1016/j.mri.2007.02.014 |
| Physiological noise over signal, grey | 0.0113 (extrapolated) | 0.0113 (extrapolated) | 0.0113 | 0.0111 | 10.1002/mrm.1240; 10.1016/j.neuroimage.2005.01.007 |

The T2* is the default. The others are options whose defaults stay as they were:

| Option | Default | Measured |
|---|---|---|
| `FunctionalSpec(amplitude_per_s="published")` | 0.27 `field_t` 1/s: 0.15, 0.4, 0.8, 1.9 | 0.26, 0.51, 0.98, 2.55 at 0.55, 1.5, 3, 7 T (activated voxels; 0.5 at 3 T over a wider region, ISMRM 2007 report 3324) |
| `amplitude_spread=(PATIENT_SPREAD, region)` | none | 0.2 between patients, from a published +- that does not say what it is |
| `Nuisance.published(field_t, run_s, seed)` | `Nuisance.typical` | below |

`Nuisance.published` holds `PhysiologicalNoise`, a frequency drift of 0.36 Hz per minute at 3 T
(10.1016/j.neuroimage.2021.118430) and a field change of 0.01 ppm over a breath (1.3 Hz at 3 T; 1.45 to 4 Hz at
7 T, 10.1002/mrm.10145). The random walk of `HeadMotion` already gives the mean framewise displacement of adults
who lie still, 0.114 mm (10.2463/mrms.mp.2020-0081). The gain drift (1 %) and the jerks stay ASSUMPTIONS.

### T2* of tissue

`r2_prime="published"`, the default, sets R2' of cortex, white matter and deep grey matter to 1/T2* less 1/T2 of the
tissue in the maps, at least 0. `r2_prime="assumed"` is the way back to the default before it: R2' of 4, 3 and 7 1/s
at 3 T, linear in the field, with the same bits. `False` leaves R2' out. Below 0.5 T nothing was measured: the default is
refused there by name.

T2* in ms, "effective" with the simulated air field (shim of order 2) in a voxel of 3 x 3 x 3 mm: the fit of 24 echoes
from 5 to 44 ms in voxels of at least 99 % one tissue, median (quartiles) over four patients and three heights:

| | Tissue, assumed | Effective, assumed | Effective, published | Measured, corrected / not corrected for dephasing through the slice |
|---|---|---|---|---|
| Cortex 1.5 T | 81 | 80 (79-81) | 89 (88-89) | 89 / 85 |
| Cortex 3 T | 78 | 75 (73-76) | 59 (58-59) | 60 / 47 |
| Cortex 7 T | 31 | 29 (28-30) | 31 (30-32) | 33 / 27 |
| White matter 1.5 T | 64 | 64 (62-65) | 71 (68-71) | 72 / 71 |
| White matter 3 T | 63 | 63 (61-63) | 54 (53-54) | 55 / 44 |
| White matter 7 T | 29 | 28 (27-28) | 28 (27-28) | 29 / 24 |
| Deep grey 1.5 T | 71 | 71 (70-73) | 58 | 59 / - |
| Deep grey 3 T | 62 | 62 (61-63) | 45 | 46 / - |
| Deep grey 7 T | 25 | 25 | 23 | 23 / - |

The measured values rest on one source, 10.1016/j.mri.2007.02.014 (six people, 2.1 x 2.1 x 8 mm, cortex also at 3 mm; read
in the table of its conference report, ISMRM 2006 number 926), which prints no spread. A second one confirms the
direction at 3 T: 42 to 52 ms in cortex and 45 to 48 ms in white matter, not corrected
(10.1002/(sici)1522-2586(199904)9:4<531::aid-jmri4>3.0.co;2-l, abstract).

The change in a 3 T scan at TE 35 ms (64 x 64, 224 mm, one 5 mm slice, `snr0` 12), before and after: signal of cortex
0.492 and 0.440, white matter 0.393 and 0.360, deep grey 0.445 and 0.372; image SNR 46 and 41, 36 and 33, 38 and 31;
temporal SNR with physiological noise 41 and 38, 34 and 31, 35 and 29. The percent change of an activation is unchanged.

Every other scan of the patient decays with the T2 of the maps unless they have been given an R2' by
`with_r2_prime` ([T2* of the tissue](patient-twin.md#t2-of-the-tissue-tissue_dephasing)), which reads the same table. A series of
such maps takes theirs and refuses another `r2_prime`. Without it one patient has a shorter T2* in a functional series
than in another gradient echo. Lesions follow the rules given there.

The simulated air field takes only 1 to 3 ms off T2* at 3 T, where the measurement lost 11 to 13 ms. The shim of order 2 is
fitted to each patient without error and the head has no sinuses or ear canals of real shape, so the twin's field is
smoother than a real one.

### Physiological noise

The noise (`functional_noise`) is a fluctuation in proportion to the signal, `lambda` of it, so the
temporal SNR saturates: `tSNR = SNR0 / sqrt(1 + (lambda SNR0)^2)` (10.1002/mrm.1240), at 88 in cortex however good
the images. White matter has 0.79 and CSF 1.42 times the `lambda` of grey matter (10.1016/j.neuroimage.2010.11.020).
A test compares image and temporal SNR of a series with the relation. ASSUMPTIONS: the shares of slow, respiratory
and cardiac noise (0.7, 0.15, 0.15; two measurements at 7 T disagree, the cycles having 3 % or 43 %), the spectra
(1/f from 0.005 to 0.1 Hz; lines about the patient's breathing and heart rate and twice the latter), the cardiac
part lying within some 4 mm of CSF, patterns 25 mm wide, and 10 % spread of `lambda` between patients.
Slices sample it at their own time, so breath and heart alias as in a scan. `noise_ratio` is its true map.

## Networks along the cortex

```python
from spectramr_io.functional_networks import Veins
from spectramr_io.functional_paradigm import Rest

rest = FunctionalSpec(Rest(networks=2, between=-0.3), seed=1, networks=("default_mode", "visual"))
task = FunctionalSpec(blocks(on_s=20, off_s=20, count=5), seed=1, networks=("motor",),
                      relative_amplitudes=(1.0, -0.45), veins=Veins())
```

`networks` replaces the drawn discs by the nodes of `functional_networks.NETWORKS`: `default_mode` (4), `motor` (2)
and `visual` (2), at published MNI places (arXiv 1603.01077, arXiv 2611.17211). A region holds the grey cells within
`radius_mm` of its node **along the ribbon**, through grey matter alone and into the neighbouring slices, so it follows
the folds and does not jump a sulcus. Regions do not overlap and leave lesions out. `record["places"]` names each
region with its place, and `moved_mm`, how far it lies from the node. Slices that do not hold a node (it lies more than
half the reach above or below them) are refused by name: the motor nodes lie some 40 mm above the centre.
`outside="drop"` leaves such a region empty, its row in the truth zero, and marks its place `dropped`; `outside="move"`
puts it into the nearest cortex of the slices, which is then not motor cortex. In the thin ribbon few voxels are more than half active;
`region_fraction` and `percent_change` keep the rest.

A `Rest` gives each network a fluctuation of its own, `between` correlates them (below 0: opposed), and `correlation` in
the result is the true matrix. For a task, network `i` follows condition `i`. `relative_amplitudes` scales each region;
below 0 the response is negative (`NEGATIVE_RATIO`, -0.45, read off a figure of a 3 T study, NeuroImage 94:263).

`Veins` gives a tenth of the cells of a region, those beside CSF first, a larger and later response: the ratio of vessels
to tissue of 10.1002/mrm.1910380220 (9.5 at 0.5 T, 9.7 at 1.5 T, 4.6 at 4 T; interpolated at 3 T, above 4 T the last one)
and a delay of 1.3 s (10.1097/00001756-199806220-00010). `vein_fraction` and `vein_courses` are its truth.

`percent_change` is exact for the cells of a voxel, veins included: the change of their summed signal at the echo time at
sustained activity. It leaves out the field across the voxel and the blur of the image.

ASSUMPTIONS: the transfer of MNI places by the semi-axes of the brain, 4 mm scatter of the nodes and 15 % of the reach
between patients, a reach of 20 mm, the correlation of 0.7, the share of cells with a vein.

## Response and event-related designs

```python
from spectramr_io.functional_paradigm import HRF, random_events

faces, houses = random_events(2, 20, duration_s=1.0, gap_s=(2.0, 6.0), seed=5)
spec = FunctionalSpec((faces, houses), seed=1, hrf=HRF.published())
```

`Events` takes any onsets, durations and weights; `blocks` and `random_events` make them. `random_events` puts the
conditions in random order with gaps of at least `gap_s[0]` and a mean of `gap_s[1]`, exponential beyond the least.

`HRF` sets the two delays and dispersions, the undershoot and `onset_s`, the time before the response starts. It varies
by `spread` (each delay, between regions), `patient_spread` (both delays together, between patients),
`dispersion_spread` and `undershoot_spread` (between regions); the last three are 0 by default. `record["responses"]`
holds the true response of each region with its peak, width and undershoot (`hrf_shape`), while `design` keeps the
response without spreads, as an analysis would.

| | Default | `HRF.published()` | Measured |
|---|---|---|---|
| Peak, s | 5.0 | 4.55 | 4.57 +- 0.41 between seven tasks, 3 T (10.1177/0271678X251325413) |
| Width at half height, s | 5.3 | 4.5 | 4.51 +- 0.45 (same) |
| Range of the peak in 20 people, s | 0 but for the 10 % of each region | 4.1 | about 4, more between people than regions (10.1016/j.neuroimage.2003.11.029) |

ASSUMPTIONS: the undershoot and the spread between regions, also in `HRF.published()`.

## Time series without a simulation per volume

`K(t, s) = K0(s) + sum_q sum_{m=1}^{M} (c_q(t) s)^m / m! K_q(s)`: `K0` is the play of the slice,
`K_q` that of region `q` alone, `c_q(t)` the fall of R2* during the readout and `s` the sample time
after the excitation. This is `1 + Q` plays per slice (plus one for breathing or cardiac R2*) and per
distinct head pose. The part of a region's signal left out is at most `x^(M+1) / (M+1)! e^x` with
`x = max |c_q s|`; `record["taylor_bound"]` holds it (`order=M`, default 2, about 4e-5). The physiology
outside the regions is taken to first order. A test compares a volume with the full simulation.

`method="shared"`, the default, plays the slice, its regions and up to 16 poses at once
(`functional_play`). The states of a slice do not depend on its proton density, so its weighted copies
share them; the poses are copies of the sequence 60 s apart, so that each starts from equilibrium to
within 1e-6. What the samples see is then found in the way that is faster (`scanner_tissue_direct.worth`):

- With little B0 variation, as a few images that all poses share, each one transform. Their weights are
  evaluated at 13 samples of a readout and interpolated to the others where they are smooth in time.
- With a field, as a sum over the occupied cells, one matrix product per pose. A fit needs two images for every
  turn by which the field drives the cells apart during the acquisition, and other ones in each pose; the
  sum does not depend on the field and has no error of a fit.
- With a field and more cells than the sum is worth, as a fit of each pose by itself.

`method="tissues"`, the default before, plays every weight and pose on its own, and `method="cells"` follows
every cell. All accept the same scanners. 4 slices of 64 x 64, 4 coils, 110 volumes, `Nuisance.typical`
(69 poses) at 3 T, in one run on a Tesla V100, with the field of `volume_b0` (-116 to 393 Hz):

| | `"shared"` | `"tissues"` | `"cells"` |
|---|---|---|---|
| Time without a field, s | 2.2 | 34 | 21 |
| Time with the field, s | 3.6 | 57 | 20 |
| Peak memory with the field, GB | 0.8 | 0.7 | 0.4 |
| Off `"cells"` without a field, of the largest sample | 4e-5 | 2e-5 | - |
| Off `"cells"` with the field, of the largest sample | 3e-6 | 2e-4 | - |

A still head takes 0.1 to 0.3 s. Between `"shared"` and `"tissues"` the median tSNR is the same to 1e-4 and that
of a voxel to 0.3 %; a percent change of 1.4 differs by 0.001 at most. The time grows with the number of
poses, so rounding them coarser (`step_mm`, `step_deg`) pays.

## Result (`FunctionalSeries`)

`kspace` `(volume, slice, coil, ny, nx)` centred; `magnitude()` its root-sum-of-squares images;
`activation`, `amplitude_per_s`, `region_fraction` on the image grid at the pose of the first volume;
`courses` `(volume, slice, region)` fall of R2* at each slice's echo; `design`
`(volume, slice, condition or network)`; `slice_times_s`; `motion` `(volume, 3)`; `b0_shift_hz`
`(volume, slice)`; `noise_ratio` `(slice, ny, nx)`; `record`, with the source of every published size.

## Limits

- R2* only: no change of blood flow or volume and its T1 effect, no spin-echo BOLD.
- Single echo. 2-D slices, so head motion is in the plane only, constant within a volume, without
  spin history; the field and coils stay with the scanner.
- One R2* per region and readout. No `Slab`, flowing blood or digitiser.
- The sequences sample the full matrix: no partial Fourier or parallel-imaging acceleration.
- `activation` marks voxels more than half active. The cortex is thin, so at 3.5 mm voxels few pass:
  use `region_fraction` for partial volumes.
