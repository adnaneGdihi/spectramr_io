# Saturation twin: magnetisation transfer and CEST

A simulated patient whose water exchanges protons with a bound pool and with dissolved pools, scanned
after an off-resonance saturation train. The result is SIMULATED data.

```python
from spectramr_io import patient_twin as pt
from spectramr_io.saturation_scan import Readout, SaturationTrain, acquire_cest, acquire_mt
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.tissue_pools import tissue_pools

patient = pt.PatientSpec("brain", "tumour", seed=3)
maps = pt.render_patient(patient, matrix=64, fov_mm=220, field_t=3.0, device="cuda")
pools = tissue_pools(maps, solutes=("amide", "guanidinium", "noe"))
scanner = ScannerCondition(3.0, 4, coil_seed=1)

mt = acquire_mt(maps, pools, scanner, offset_hz=2000.0, noise_seed=1,
                train=SaturationTrain(b1_ut=5.0, pulse_ms=10.0, shape="gaussian"),
                readout=Readout("gradient_echo", (64, 64), tr_ms=40.0, te_ms=8.0, flip_deg=8.0,
                                sequence={"dummies": 60}))
without, saturated = mt.kspace                    # (coil, ny, nx) each: MTR = 100 (S0 - S) / S0

cest = acquire_cest(maps, pools, scanner, offsets_ppm=[-300, -4, -3.5, -3, 0, 3, 3.5, 4], noise_seed=1,
                    train=SaturationTrain(b1_ut=1.5, pulse_ms=100.0, pulses=20),
                    readout=Readout("echo_planar", (64, 64), tr_ms=5000.0, te_ms=40.0, flip_deg=90.0,
                                    sequence={"dwell_us": 4.0}))
series, offsets = cest.kspace, cest.offsets_ppm   # (offset, coil, ny, nx)
```

`weight` of the result is the noise-free truth: water magnetisation before the excitation over the steady
state of a single pool without saturation (gradient echo) or over equilibrium (echo planar).
`bound_fraction` is the bound pool's share of the protons. B0, B1+, coils, noise, T2' (`t2_prime_ms=`),
gradient delay, eddy currents and nonlinear gradients are those of [the scanner twin](scanner-twin.md);
`Readout.lines` undersamples. The noise of image `e` is drawn from a seed derived from `noise_seed` and `e`,
so scans of consecutive seeds share none. The maps' device chooses the backend.

Offsets are in ppm from the nominal water line, positive downfield: amide at +3.5, the Overhauser pool from
-1.75 to -3.75 with its mean, `SOLUTES["noe"].ppm`, at -2.75. A positive `b0_hz` moves every line up.
Saturation amplitudes are in microtesla, root mean square over one pulse, times the local `b1_scale`.

`noise_std` `(image, ny)` is the noise level of each line, per real and imaginary part, with or without a
seed: add `noise_std * randn` to a scan of `noise_seed=None` for a noisy version without solving again.

`check_saturation(train=, readout=, scanner=, offset_hz= or offsets_ppm=, field_t=, fov_mm=, slice_mm=, ...)`
raises every refusal of a configuration, among them a train that does not fit the TR, without solving or
playing. `maps=` and `pools=` add those that depend on them; both acquisitions call it.

## Motion between the images

The images of a pair or a series are subtracted or divided, so a head that moves between them leaves
edges in the ratio. `poses`, `(image, 3)`, is where the head lies in each: shifts along x and y in mm
and a rotation about z in degrees about the isocentre, as `functional_series` has them.

```python
from spectramr_io.functional_nuisance import HeadMotion, draw_poses

poses = draw_poses(HeadMotion(walk_mm=0.5, walk_deg=0.5), 2, seed=7)     # (2, 3), the first at rest
moved = acquire_mt(maps, pools, scanner, poses=poses, ...)
still = acquire_mt(maps, pools, scanner, ...)                            # the reference: same seed, no poses
moved.motion                                                             # (2, 3): register with these
```

B0, B1+ and the coils stay with the scanner: the train and the readout act with the field where the
head lies, between cells by linear interpolation. The noise does not depend on the poses. `weight` and
`bound_fraction` stay on the grid of the maps, the head at rest. With all poses 0 the scan is that
without them, to the bit. With uniform B0 and B1+ the magnetisation is that of the still series.

The head is still within an image: `ScannerErrors.motion` is refused by name, and so is motion out of the
plane, for which `poses` has no column.

In an echo-planar series the magnetisation goes on from image to image: what one leaves to the next is
computed with the B0 and B1+ of the place where the head lay in **that** image, its excitation included,
and the next train then acts with those of the new place. An image at rest after one that moved therefore
differs from the still series. Before this version a series was solved as if the head had always lain where
it lies in the image at hand; echo-planar series with `poses` and maps of B0 or B1+ have changed. A
gradient-echo image is in the steady state of its own pose and has not, beyond rounding.

A moving series costs hardly more than a still one (64 x 64, one P100, maps of B0 and B1+, the whole
`acquire_mt` or `acquire_cest`; Gaussian or block train):

| Scan | Lines | Still, s | A pose per image, s |
|---|---|---|---|
| pair, gradient echo | 1 | 0.21 / 0.20 | 0.27 / 0.26 |
| pair, gradient echo | 7 | 0.24 / 0.30 | 0.30 / 0.36 |
| ten offsets, echo planar | 1 | 0.32 / 0.24 | 0.40 / 0.33 |
| ten offsets, echo planar | 7 | 1.85 / 2.35 | 1.93 / 2.43 |

## Model

The Bloch-McConnell equations of each cell: `x, y, z` of water and of every solute, `z` of the bound
pool, exchange of first order between water and each pool, solved over steps of constant
RF (`kernels/saturation`, float64). The bound pool absorbs RF at the rate `pi w1^2 g(offset)`,
the offset taken from the centre of its own line
([Henkelman 1993](https://doi.org/10.1002/mrm.1910290607)) with a super-Lorentzian `g`
([Morrison 1995](https://doi.org/10.1006/jmrb.1995.1111)), or `lineshape="gaussian"` / `"lorentzian"`.

A cycle is excitation, recovery, train, spoiler, `delay_ms`. A gradient echo has one train per line and
every image is in its steady state. An echo-planar image has one train and one excitation; images
follow each other every `tr_ms`, the first from equilibrium, and each starts with what the one before
left, in the fields it had. The proton density times `weight` is then scanned by `play`; inverted cells (a train near the
water line can leave them) are played alone and subtracted.

T1 and T2 of the maps are observed values. The water pool's own R1 is set so that the slowest rate of the
exchanging system is `1/T1`; T2 is taken as that of water with its bound pool.

## Values

`pool_table()` lists every number with its status and reference. Ratios are protons per proton of water
(111 M). Relaxation of the pools and their ppm are the same for all tissues.

| Tissue | Bound ratio | Rate, 1/s | T2, us | Status |
|---|---|---|---|---|
| cortical grey | 0.050 | 40 | 9 | [van Zijl 2018](https://doi.org/10.1016/j.neuroimage.2017.04.045), Table 1 |
| white matter | 0.139 | 23 | 10 | [Stanisz 2005](https://doi.org/10.1002/mrm.20605), in vitro; copied from the pulseq-cest library, the paper's table was not read |
| deep grey | as cortical grey | | | assumption |
| cerebellum and brainstem | mean of grey and white | | | assumption |
| CSF, ventricle, fat | none | | | assumption |
| tumour | white matter x 0.27 | as white | as white | from the fractions 6.0 % and 1.7 % of [Tozer 2011](https://doi.org/10.1002/nbm.1614): seven gliomas of grade II, one of grade III |
| oedema | white matter x 0.35 | as white | as white | assumption: the 2.2 % that Tozer 2011 found is of normal-appearing tissue around the tumour |
| MS lesion | white matter x 0.65 | as white | as white | size is an assumption; the fall is reported by [Davies 2004](https://doi.org/10.1191/1352458504ms1105oa), which also found a longer bound T2, not modelled |
| enhancing MS lesion | white matter x 0.4 | as white | as white | size is an assumption; most abnormal at enhancement: [Levesque 2010](https://doi.org/10.1002/mrm.22244) |
| stroke | mean of grey and white | | | assumption |

The line of the bound pool is centred 2.34 ppm upfield of water (`bound_ppm` = -2.34): measured in
white matter of five people at 3 T, 2.34 (0.17) ppm
([Hua 2007](https://doi.org/10.1002/mrm.21387)). For every other tissue, lesions included, it is the same
number as an assumption. The pulseq-cest white-matter file has -3 ppm, which it chose to match an asymmetry.

| Pool | ppm | Protons, mM | Rate, 1/s | T2, ms |
|---|---|---|---|---|
| `amide` | 3.5 | 72 | 30 | 100 |
| `guanidinium` (creatine) | 2.0 | 20 | 1100 | 170 |
| `amine` (glutamate) | 3.0 | 20 | 5500 | 200 |
| `noe` | -1.75, -2.25, -2.75, -3.25, -3.75 | 100 in each | 16 | 5 |

These are grey-matter values of van Zijl 2018. `noe` is one pool to the user: `noe_ratio` counts all five
lines, which share it equally. The hydroxyl pool of that table (0.9 ppm, 45 mM, 2000 1/s) is left out. Other
tissues have the same solutes, an assumption, except:

* tumour: amide x 1.3 and `noe` x 0.62, the fitted fractions of tumour over normal tissue in **rats** with
  9L tumours at **9.4 T**, 0.13 over 0.10 % and 0.95 over 1.53 %
  ([doi:10.1002/mrm.29675](https://doi.org/10.1002/mrm.29675), Table 1), applied to human values;
* stroke: amide rate x 0.40 (slower with acidosis: [Zhou 2003](https://doi.org/10.1038/nm907); a pH fall
  of 0.4 assumed).

Human data do not agree on the amide of tumours. It was higher in rat glioma
([Zhou 2003](https://doi.org/10.1002/mrm.10651)); in human glioma
[Heo 2016](https://doi.org/10.1002/jmri.25108) found less `noe` and no significant difference of amide.

T1 of the bound pool, 1 s, is the value van Zijl 2018 simulates with (caption of Fig. 4). T1 of the solutes
(1.3 s) is an assumption.

Every other tissue (muscle, liver, cartilage, blood, ...) is **unknown and refused by name**; give
`tissue_pools(values={"muscle": {"bound_ratio": ...}})` for it. The values serve 1.5 to 7 T; other
fields need `extrapolate=True`, which the record then says. Line positions scale with the field, pool
sizes and exchange rates do not.

## Spread between patients and within a tissue

Without it every patient has the same pools, and a map of the bound fraction is a map of the tissues.

```python
pools = tissue_pools(maps, pool_cv="table", pool_spatial_cv="table")            # the values below
pools = tissue_pools(maps, pool_cv=0.1, pool_spatial_cv=0.05, pool_length_mm=15)  # one number for all
pools = tissue_pools(maps, pool_cv={"white_matter": {"bound_ratio": 0.1}})        # the rest does not vary
```

`pool_cv` multiplies each ratio and rate of a label by `1 + cv z`, one `z` per patient, label and quantity,
as `PatientSpec.tissue_cv` does for T1, T2, PD and ADC. `pool_spatial_cv` multiplies it again by
`1 + cv z(x)`, a smooth field per quantity that all tissues of the patient share: white noise under a
Gaussian of standard deviation `pool_length_mm` in three dimensions, so its correlation is `1/e` at twice
that and slices of one patient fit together. `z` is clipped at two deviations and rescaled, so the spread
that comes out is the one asked for (that of `tissue_cv` is 4 % below its number). Lesions are drawn like
tissues, each label on its own. T2 and the position of the lines do not vary.

The draws come from the patient's seed (`maps.record["seed"]`, or `seed=`) by `derive_seed`. They do not
depend on the solutes asked for, the matrix, the field of view (400 mm at most) or the slice.
`record["spread"]` holds the seed, what was asked and `patient_values`, the value of every quantity per
label before the variation in space; `TissuePools.values` are the maps with it. Without the options
nothing is drawn, and the pools are those of before to the bit. A spread under which some draw could
bring a value below a tenth of its table value is refused, whatever the seed.

**Relation to T1: none.** In brain R1 rises with the bound ratio, `R1 = 0.31 + 4.47 ratio` over grey
matter, white matter and voxels shared with CSF in 11 people
([Yarnykh 2021](https://doi.org/10.1109/TMI.2021.3088258)). The means of the tables hold that relation
between tissues; the spread about them is drawn independently of the T1 of the patient. So the T1 map says
nothing about how a patient's bound ratio differs from that of others, less than it does in reality.

The values of `"table"` (rows `*_cv` and `*_spatial_cv` of `pool_table()`):

| Spread | Value | Status |
|---|---|---|
| bound ratio between patients, white matter | 0.031 | from the fraction 12.34 (0.34) % of 11 people, Yarnykh 2021 |
| the same, cortical grey | 0.019 | from 6.33 (0.11) % of all grey matter, the same paper |
| bound ratio, deep grey; cerebellum and brainstem | as cortical grey; as white matter | assumption |
| amide ratio, white and grey matter | 0.12, 0.14 | assumption: the spread between 12 people of an amide contrast, 12.6 and 15.2 %, less that of a repeated scan ([Cronin 2024](https://doi.org/10.1038/s41598-024-75777-4)), all given to the ratio |
| `noe` ratio, white and grey matter | 0.027, 0.039 | assumption, likewise, from 3.4 and 4.2 % |
| bound rate, other solutes, rates of solutes | 0.10 | assumption |
| lesions, bound ratio; all else | 0.20; 0.10 | assumption |
| within a tissue, all quantities | 0.05, lesions 0.10 | assumption |
| `pool_length_mm` | 15 | assumption |

For the rate and the variation within a tissue no usable measurement was found.
[Dortch 2011](https://doi.org/10.1002/mrm.22928) gives 11.4 (1.2) % and 11 (2) 1/s for white matter over
nine people and four regions together, but two scans of one person there differ by 1.6 % and 3 1/s
(standard deviation), so the repeat error alone accounts for that spread. The measured spread between
healthy people is small: for a network to have to measure the bound pool, give more than the table.

Drawing takes 5 ms per patient for `pool_cv` and 40 ms with `pool_spatial_cv` for eight quantities, on the
host (P100 node); the field is interpolated on the device of the maps.

## Asymmetry against measurements

`100 (Z(-d) - Z(+d))` in percent, homogeneous field:

| | White matter | Oedema | Tumour rim |
|---|---|---|---|
| 3 T, 3.5 ppm, 20 blocks of 100 ms, 1.5 uT | -1.9 | -2.5 | -1.1 |
| 7 T, 3.3 ppm, 5 Gaussian pulses of 100 ms, 100 ms apart, 0.7 uT rms of a pulse | -2.2 | -1.4 | -0.9 |
| the same, 0.7 uT rms of the train | -3.2 | -2.0 | -1.3 |
| measured with that train, [Paech 2014](https://doi.org/10.1371/journal.pone.0104181) | -8.4 | -3.6 | -2.0 |

The last row is of normal-appearing white matter, peritumoral hyperintensity and enhancing tumour. The twin
has their order and sign at 7 T and 38, 55 and 66 % of their size with the stronger reading of the amplitude
(the paper gives the average over the train). No value was changed to come closer. What may explain the rest
is not established: the parabola near water (below), sizes and rates of grey matter used for the solutes of
white matter, the T1 and B1 of the subjects, and a readout that is not that of the paper.

Most of the asymmetry of white matter is the shift of the bound line: with `bound_ppm` 0 the third row
would be -0.6, -0.8 and -0.4. At 3 T the tumour lies above white matter for its solutes; with those
of white matter it would lie below (-2.7). Oedema lies below white matter at 3 T, because less of the
bound pool leaves more of the Overhauser effect visible. That is a result of the assumptions, not a
finding.

## Cost and accuracy of the solution

A train of shaped pulses acts on the magnetisation itself: a Chebyshev series of the generator, whose cost
grows with the number of lines, not with its cube, because the pools meet in water alone. The steady state
of a gradient echo is found by conjugate residuals, a few cycles instead of one per pool. The series
leaves out less than 1e-9 of the equilibrium magnetisation per train, and the residual of a cycle is below
1e-10. Block pulses, and trains of so many shaped pulses that it is cheaper, are solved by matrix
exponentials. Both agree within 1e-6 with an independent matrix-exponential solution at 1.5, 3 and 7 T, on
and off resonance, from 0.3 to 12 uT with eight lines, on the CPU and CUDA
(`tests/test_saturation_prepare.py`), and with each other within 2e-7
(`kernels/saturation/tests_action.rs`).

Seconds for a brain slice at 3 T with the default seven lines, twofold oversampled, the readout not
included. The first call on CUDA in a process also compiles the kernel (about 12 s).

| | P100, matrix 64 | P100, matrix 128 | 8 CPU cores, matrix 64 |
|---|---|---|---|
| MT pair, one Gaussian pulse of 10 ms, steady state | 0.04 | 0.10 | 0.3 |
| 10 offsets, 5 Gaussian pulses, echo planar | 0.5 | 1.3 | 4.4 |
| 10 offsets, 5 Gaussian pulses, gradient echo | 1.3 | 3.4 | 18 |
| 10 offsets, 20 blocks of 100 ms, echo planar | 1.7 | 5.3 | 2.3 |

## Limits

* The super-Lorentzian diverges on resonance. Within 1 kHz of the centre of the bound line a parabola in
  the offset replaces it, with the same value and slope at 1 kHz. This is a convention, and it sets the
  bound pool's share of a CEST spectrum near water: 1 kHz is 7.8 ppm at 3 T and 3.4 ppm at 7 T, so at 3 T all
  offsets from -10.2 to +5.5 ppm lie inside the parabola.
* Fat is not a pool of water: it keeps its own line near -3.5 ppm, and a train there saturates it
  directly.
* Transverse water is taken as spoiled before each train and each excitation. For a gradient echo with a
  short TR the weight multiplies the steady state of the phase graph, which has its own small transverse
  coherences.
* The approach to the steady state of a gradient echo is that of the single pool: give enough `dummies`.
* The pulses of a train keep one phase and nothing is spoiled between them. The excitation does not
  saturate the bound pool.
* The ratio of a lesion depends on its longer T1 as well as on its bound pool, and the two oppose each
  other: at 3 T the MS lesion of the table is 3 points below white matter at a flip of 15 degrees and
  less than 1 point below at 8. Simulate the PD- and T1-weighted scans too (other `flip_deg` and `tr_ms`)
  to correct for T1.
* The train is not in the `.seq` file and its power is not checked against SAR or hardware limits.
* Not modelled: a dipolar reservoir, exchange between solutes, pH and temperature (other than through
  `values`), a relation of the spread of the pools to T1.
* Refused by name: stacks, flowing blood, motion within an image, slice profiles, frozen contrasts, 3-D readouts.

Fits of such data are inverse problems and not part of the twin. The percentage
`100 (S0 - S) / S0` and the asymmetry `Z(-d) - Z(+d)` have the signs used here.
