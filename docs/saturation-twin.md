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

B0, B1+ and the coils stay with the scanner (the field of the head itself goes along by
[`carry_b0`](scanner-twin.md#what-moves-with-the-patient)): the train and the readout act with the field where the
head lies, between cells by linear interpolation. The noise does not depend on the poses. `weight` and
`bound_fraction` stay on the grid of the maps, the head at rest. With all poses 0 the scan is that
without them, to the bit. With uniform B0 and B1+ the magnetisation is that of the still series.

The head is still within an image: `ScannerErrors.motion` is refused by name, and so is motion out of the
plane, for which `poses` has no column.

In an echo-planar series the magnetisation goes on from image to image: what one leaves to the next is
computed with the B0 and B1+ of the place where the head lay in **that** image, its excitation included,
and the next train then acts with those of the new place. An image at rest after one that moved therefore
differs from the still series. A gradient-echo image is in the steady state of its own pose.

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
| deep grey | 0.062 | *40* | *9* | [Hou 2024](https://doi.org/10.1038/s41598-024-67445-4), 3 T, 17 people: mean of thalamus, caudate, putamen and pallidum, 6.00 (0.41), 5.53 (0.58), 5.79 (0.50) and 6.02 (0.83) % |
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
lines, which share it equally. Two more can be asked for by name: `hydroxyl` at 0.9 ppm (that of myo-inositol in
the same table, 45 mM, 2000 1/s, T2 55 ms; glycosaminoglycan and glycogen outside the brain) and
`phosphocreatine` at 2.6 ppm, which is empty in the brain. The kernel takes eight lines: the three default
solutes have seven, so one more fits, not two. Other tissues of the brain have the same solutes, an
assumption, except:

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

The values serve 1.5 to 7 T; other fields need `extrapolate=True`, which the record then says. Line
positions scale with the field, pool sizes and exchange rates do not. That holds for all tissues.

### Outside the brain

| Tissue | Bound fraction, % | Rate, 1/s | T2, us | Measured in |
|---|---|---|---|---|
| cartilage | 12.5 | 50.7 | 6.5 | patella of 20 people, 3 T: [Sritanyaratana 2014](https://doi.org/10.1016/j.joca.2014.06.004) |
| damaged cartilage | 12.8 | 41.8 | 6.8 | 11 people with osteoarthritis, the same paper |
| meniscus | 11.5 | *50.7* | *6.5* | 20 people, 3 T, ultrashort echo: [Athertya 2022](https://doi.org/10.3390/s22197459) |
| muscle | 8.0 | 50.9 | 5.9 | calf of 10 people, 3 T: [Sinclair 2010](https://doi.org/10.1002/mrm.22562) |
| liver | 5.7 | 55 | 8.3 | one person, 3 T: [Yarnykh 2015](https://doi.org/10.1002/nbm.3437) |
| spleen | 3.9 | *55* | *8.3* | two patients, the same paper |
| renal cortex, medulla | 6.4, 4.7 | *55* | 10.7, 10.5 | 10 **pigs**, 3 T: [Jiang 2022](https://doi.org/10.1097/RLI.0000000000000843) |
| myocardium | 4.1 | *50.9* | *5.9* | 10 people: [Lopez 2021](https://doi.org/10.1002/mrm.28577), abstract only read |
| infarct | 2.8 | *50.9* | *5.9* | ratio of fibrotic to remote myocardium, 3.12/4.68, the same abstract |
| blood | 1.0 | 10.3 | 93 | **ex vivo**, 7 T, six pools with Lorentzian lines: [Shah 2018](https://doi.org/10.1016/j.neuroimage.2017.10.053) |
| prostate, peripheral and transition zone, cancer | 2.9, 5.4, 4.9 | *55* | *8.3* | see below |
| *liver lesion, infarct oedema, fatty liver* | *3.5, 3.3, 5.7* | *55, 51, 55* | *8.3, 5.9, 8.3* | not measured |
| *lung, bowel* | *2.9, 3.8* | *50.9* | *5.9* | not measured |
| fat, marrow, fluid, urine | none | | | taken to have none |

Numbers in italics are assumptions; `pool_table()` has the ratio, status and reference of each. All fits are in
vivo at body temperature with two pools and a super-Lorentzian line, unless the table says otherwise.
**Fractions of different models are not interchangeable**: blood is the case here, its Lorentzian T2 is used
with whatever `lineshape` the pools have.

No fitted bound pool of the prostate was found. The three values are those that give the transfer ratios
measured in patients at 3 T, 20.0, 26.9 and 25.0 %
([Barrett 2018](https://doi.org/10.1007/s00330-017-5169-1)), with the pulse of that paper, the T1 and T2 of the
twin and the rate and bound T2 of liver. A rate of 40 1/s instead changes them by 3 %, a bound T2 of 6 or
10.5 us by 17 and 10 %, another shape of the pulse by up to 20 %.

The solutes were measured for few of these tissues:

| Tissue | Solutes of its own |
|---|---|
| muscle | `guanidinium` 80 mM (10 mM creatine, 39.6 mM phosphocreatine: [Ju 2024](https://doi.org/10.1002/mrm.29907)) at 648 1/s ([Henriet 2026](https://doi.org/10.1002/nbm.70352)); `phosphocreatine` 79 mM of protons at *200* 1/s; `hydroxyl` *300 mM, glycogen* |
| myocardium, infarct | *`guanidinium` 76 mM, `phosphocreatine` 24 mM*; both x 10/26 in an infarct ([Bottomley 1998](https://doi.org/10.1016/s0140-6736(97)06402-7)) |
| cartilage, damaged, meniscus | *`hydroxyl` 0.27 % at 1000 1/s ([Brinkhof 2018](https://doi.org/10.1007/s00330-017-5277-y)), 0.12 %, 0.07 %* |
| liver | *`hydroxyl` 600 mM, glycogen of a fed liver* |
| blood | amide 0.78 % at 33 1/s, `guanidinium` 0.39 % at 339 1/s, `noe` 3.2 % at 5.7 1/s, all of Shah 2018 |
| prostate cancer | *amide x 1.3* |

The glycosaminoglycan of cartilage is the pool that Brinkhof 2018 simulate with, not a fit. With their train at 7 T
the twin shows an effect of 4.1 % where they measured 2.6 to 12.4 % in healthy cartilage; the 2 % at 1500 1/s of
[Clark 2016](https://doi.org/10.1002/mrm.25987) would show 19 %.

The rate of creatine is disputed: 151 1/s in mice (Ju 2024), 648 or 1161 1/s in human leg with and without
a correction of the background (Henriet 2026). Where nothing was measured, the solutes hold the **numbers of
grey matter, marked as an assumption**. T2 and place of a solute are the same in all tissues; the amide line
of blood was fitted 70 times broader.

```python
pools = tissue_pools(maps, measured=("bound_ratio", "bound_rate"))  # raises where one of these is assumed
pools.record["assumptions"]                       # {"spleen": ["bound_rate", ...], ...}
tissue_pools(maps, measured=("bound_rate",), values={"spleen": {"bound_rate": 40.0}})   # your own number
```

Joint fluid where cartilage is lost and the fat of a fatty liver carry the label of the lesion but get no
pools: the first is told by a T2 above 200 ms, the second by its place on the frequency axis. The pancreas of an
abdomen (`PatientSpec(details=("pancreas",))`) has no values and is refused by name.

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
| bound ratio, deep grey | 0.105 | from the four deviations of Hou 2024, mean 0.58 of 5.84 %; repeats are not taken off |
| bound ratio, cerebellum and brainstem | as white matter | assumption |
| amide ratio, white and grey matter | 0.12, 0.14 | assumption: the spread between 12 people of an amide contrast, 12.6 and 15.2 %, less that of a repeated scan ([Cronin 2024](https://doi.org/10.1038/s41598-024-75777-4)), all given to the ratio |
| `noe` ratio, white and grey matter | 0.027, 0.039 | assumption, likewise, from 3.4 and 4.2 % |
| bound rate, other solutes, rates of solutes | 0.10 | assumption |
| lesions, bound ratio; all else | 0.20; 0.10 | assumption |
| bound ratio of cartilage, meniscus, muscle | 0.08, 0.23, 0.14 | from the deviations between people of the papers above |
| of liver, myocardium, renal cortex and medulla | 0.05, 0.15, 0.15, 0.25 | likewise; kidneys of pigs. Repeats of a scan are not separated |
| of the other organs; all else outside the brain | 0.10 | assumption |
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

**The asymmetry at 3.5 ppm is not quantitative.** `100 (Z(-d) - Z(+d))` in percent, each with the paper's own
saturation, readout and definition, solved by a separate double-precision program, against people. The spread
is between people; where a paper gives none, a deviation is counted in units of 0.5. The last column is the
table `noe_liu_2013`.

| | Tissue | Measured | Twin | Deviation, spreads | `noe_liu_2013` |
|---|---|---|---|---|---|
| 3 T, 0.6 uT, 75 pulses of 20 ms, half duty (Sun, in [Zhou 2022](https://doi.org/10.1002/mrm.29241)) | white | -4.2 | -0.9 | 6.5 | -2.5 |
| 3 T, 1 uT, 500 ms ([Zhao 2011](https://doi.org/10.1002/mrm.22891), 4 people) | white | about -2.2 | -1.4 | 1.6 | -2.6 |
| the same, 2 uT | white | 0.21 (0.17) | -1.7 | -11.2 | -2.7 |
| the same, 4 uT | white | about 2.2 | -0.6 | -5.5 | -0.9 |
| 3 T, 2 uT, 4 x 200 ms ([Kroh 2025](https://doi.org/10.1002/nbm.70177), 10 people) | white | 0.03 (0.45) | -1.7 | -3.9 | -2.7 |
| the same | cortical grey | 0.33 (0.50) | -1.9 | -4.4 | -1.9 |
| the same train ([Zhang 2016](https://doi.org/10.1007/s00330-015-4188-z), children, value at maturity) | white | -0.44 | -1.7 | -2.6 | -2.7 |
| the same | deep grey | 0.79 | -1.9 | -5.3 | -1.9 |
| 7 T, 3.3 ppm, 5 Gaussian pulses of 100 ms, 0.7 uT rms of the train ([Paech 2014](https://doi.org/10.1371/journal.pone.0104181)) | white | -8.4 (1.2) | -3.6 | 4.0 | -4.5 |
| 7 T, 25 ms pulse of 1 uT peak ([Jones 2012](https://doi.org/10.1002/mrm.23141)) | white | -3.5 (1.3) | -1.2 | 1.8 | -1.9 |
| the same | cortical grey | -1.5 (1.3) | -0.4 | 0.9 | -0.4 |
| the same | caudate | -2.7 (2.6) | -0.5 | 0.8 | -0.5 |

The sum of squared deviations is 270 at 3 T and 21 at 7 T, and 445 and 14 with `noe_liu_2013`; with no spread
taken below 0.5 it is 157 and 21, and 183 and 14.

What is wrong, as far as it is known:

* **It is not the comparison.** The 0.17 of Zhao 2011, of four people, makes one point out of eight half of the
  sum, but with 0.5 for it the point still lies 3.8 spreads away. Three papers with two trains and two
  readouts agree on zero at 2 uT, all divide by an unsaturated image, and the twin is below zero at every
  amplitude, so no other reading of the amplitude helps. T1 from 0.8 to 1.3 s changes 0.2.
* **It is the dependence on the amplitude.** Measured, the asymmetry of white matter runs from -4 at 0.6 uT to +2 at
  4 uT; the twin stays between -0.6 and -1.7. It has too little slow Overhauser effect at low amplitude and
  too little downfield exchange at high amplitude, 2 to 3 points at 2 uT and above.
* **What makes up the twin's value** at 2 uT in white matter: without the shift of the bound line it is -0.5,
  without the Overhauser pool -0.7, without either +0.5. The shift must stay: with it the asymmetry is -3.4 at
  10 ppm, where the solutes do not reach and "a few percent" are measured
  ([Hua 2007](https://doi.org/10.1002/mrm.21387),
  [van Zijl 2018](https://doi.org/10.1016/j.neuroimage.2017.04.045)); without it, -0.1.
* **No published pool fills the gap.** The amine of the table adds 0.07, `hydroxyl` 0.02. Three times
  the rate of the amide, its size doubled, or the bound line of 500 or 1500 Hz (Limits) bring no agreement
  either.

Therefore: use differences between tissues of one scan, not the level of the asymmetry; do not train a
network to give the APT-weighted value of healthy brain in percent. The record of a CEST scan says so:
`record["asymmetry_check"]` holds `quantitative: False` and the comparison above that is nearest in field and
amplitude (`tissue`, `field_t`, `b1_ut`, `measured`, `simulated`, `doi`). `nearest` is None more than 0.5 T from
3 and 7 T, and when white matter is not that of a table (`values=`, or pools made by hand).

`tissue_pools(maps, table="noe_liu_2013")` takes the Overhauser pool of white matter 2.03 times that of grey
matter, the ratio 2.39 to 1.18 % of [Liu 2013](https://doi.org/10.1002/mrm.24560) at 7 T;
[Geades 2017](https://doi.org/10.1002/mrm.26459) has 5 and 3 %. The table `standard` copies grey matter. MS
lesions, stroke, cerebellum and brainstem follow; grey matter, oedema and tumour are the same in both. It is
closer at 7 T and below 1 uT, and farther at 2 uT and 3 T. Only the ratio is taken: the size, rate (26 1/s) and
T2 (0.34 ms) of Liu 2013 belong to a model of one broad line on a bound pool centred on water, and all of it
together fits the table above worse than either. The record names the table.

Magnetisation transfer is closer. With the train of Zhang 2016 at 15.6 ppm the ratio is 30 % in white matter,
measured 32 to 35 % in that of the lobes. **Deep grey matter has too little**: 20 % against 28 to 32 % in
caudate, putamen and thalamus of children, at maturity. The fraction of Hou 2024 is used because its model is
that of the twin: super-Lorentzian line, 40 1/s and 10 us held. Fits differ: [Yarnykh
2012](https://doi.org/10.1002/mrm.23224) has 7.2, 6.8 and 8.9 % in putamen, caudate and thalamus of two people,
which would give 25 %, and 14.2 % in white matter. The 11 to 17 % of [van Gelderen
2017](https://doi.org/10.1002/mrm.26304) come with a rate near 10 1/s and do not fit this table. Hou 2024 has
5.2 % in cortex and 10.3 % in white matter, against 4.7 and 12.2 % here.

At 7 T, for one reading of the amplitude of Paech 2014 ("pulse-train-average" 0.7 uT) in white matter, oedema
and tumour rim, measured -8.4, -3.6 and -2.0 (1.2 each):

| | White matter | Oedema | Tumour rim |
|---|---|---|---|
| 0.7 uT rms of a pulse | -2.5 | -1.9 | -1.4 |
| 0.7 uT rms of the train | -3.6 | -2.6 | -1.9 |
| 0.7 uT linear mean of the train | -5.3 | -3.9 | -3.0 |
| 1.14 uT rms of a pulse, which gives the `Z(+3.3)` of 0.855 seen in one patient | -4.3 | | |

Oedema and tumour are inside the spread, white matter is not. At 3 T the tumour lies above white matter for
its solutes; with those of white matter it would lie below. Oedema lies below white matter at 3 T, because less
of the bound pool leaves more of the Overhauser effect visible: a result of the assumptions, not a finding.

## Cost and accuracy of the solution

A train is solved in one of two ways. One shaped pulse, and on the CPU a train of them, acts on the
magnetisation itself: a Chebyshev series of the generator, whose cost grows with the number of lines, not with
its cube, because the pools meet in water alone. The steady state of a gradient echo is then found by conjugate
residuals, a few cycles instead of one per pool. The series leaves out less than 1e-9 of the equilibrium
magnetisation per train, and the residual of a cycle is below 1e-10. Block pulses, on CUDA any train of two or
more pulses, and on the CPU trains of so many shaped pulses that it is cheaper, are matrices: the matrix
exponentials of one pulse and one gap, and their power. This holds because the pulses of a train are equal, keep
one phase and are not spoiled in between; `SaturationTrain` takes no value per pulse. The images of a scan may
differ in offset and power.

Both agree within 1e-6 with an independent matrix-exponential solution at 1.5, 3 and 7 T, on and off resonance,
from 0.3 to 12 uT with eight lines, on the CPU and CUDA (`tests/test_saturation_prepare.py`), and with each other
within 2e-7 (`kernels/saturation/tests_action.rs`). Rounding does not build up in the power: 80 pulses at 7 T, from
resonance to 100 ppm, are within 2e-7 of that solution (`tests/test_saturation_trains.py`), and the largest
difference seen was 5e-8, the rounding of the float32 result. On CUDA a group of threads shares the matrices of a
cell in shared memory: 7 MiB on the device at matrix 128 with seven lines, where one shaped pulse takes 260.
The matrix costs the same for any number of pulses, so it loses a little for two short ones: two pulses of 10 ms
at matrix 128 take 0.04 to 0.15 s longer than on the magnetisation itself (V100, eight offsets).

Seconds for a brain slice at 3 T with the default seven lines, twofold oversampled, the readout not
included. The first call on CUDA in a process also compiles the kernel (about 13 s).

| | V100, matrix 64 | V100, matrix 128 | 8 CPU cores, matrix 64 |
|---|---|---|---|
| MT pair, one Gaussian pulse of 10 ms, steady state | 0.06 | 0.17 | 0.3 |
| 10 offsets, 5 Gaussian pulses, echo planar | 0.40 | 1.5 | 4.4 |
| 10 offsets, 5 Gaussian pulses, gradient echo | 0.46 | 1.7 | 18 |
| 10 offsets, 20 blocks of 100 ms, echo planar | 0.09 | 0.25 | 2.3 |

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
