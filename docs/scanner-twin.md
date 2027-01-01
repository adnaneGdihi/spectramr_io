# Scanner twin

`spectramr_io.pulseq` reads Pulseq `.seq` files (1.4.x and 1.5.x text) and writes a Cartesian spin
echo with an optional diffusion pair. `spectramr_io.scanner_twin.scan` plays such a sequence through
tissue maps and returns k-space. The result is SIMULATED data and supports no statement about a real
scanner or patient.

```python
from spectramr_io.pulseq import SpinEchoProtocol, read_pulseq, write_spin_echo
from spectramr_io.scanner_twin import ScannerCondition, scan

text = write_spin_echo(SpinEchoProtocol(tr_ms=4000, te_ms=90, matrix=(128, 128), fov_mm=(224, 224),
                                        slice_mm=5, dwell_us=20, lines=range(128), b_value=1000))
result = scan(read_pulseq(text.encode()), maps, ScannerCondition(3.0, 4, coil_seed=0), noise_seed=1)
```

`maps` is any object with `t1_ms`, `t2_ms`, `pd`, `adc`, `ppm` (float32 tensors on the object grid,
a whole multiple of the image matrix), `adc_known`, `field_t`, `fov_mm` and `slice_mm`. Their device
picks the CPU or the CUDA path.

## Model

Hard pulses at the RF centres with flip angles scaled by B1, ideal crushers, no transverse
magnetisation left at the next excitation. For line `l`,
`S_l = PD |Mz_l sin a| sin^2(r/2) exp(-TE/T2) exp(-b_l ADC)`. The noise standard deviation per coil,
sample and component is `1 / (snr0 g V sqrt(T_acq))`, `V` the voxel volume in mm^3 and `T_acq`
the sampled time of the full matrix in s. `g` is the SNR over that at 3 T: signal grows as `B^2`, body
noise as `B` and coil noise as `B^(1/4)` (Hoult and Lauterbur 1979), so SNR goes as `B^(7/4)` where the
coil dominates and as `B` where the body does. They are equal at `noise_crossover_t`, 0.5 T by default;
published values lie between 0.25 and 1 T and depend on the coil. The default `snr0` is an assumption.

Do not carry the 3 T default down to low field: at 47 mT it gives an SNR about 20 to 40 times below that
of a real head coil. `snr0_field_t` names the field `snr0` was measured at. On nine people scanned at
46.6 mT (Zenodo 19661402, one coil, 3-D fast spin echo) `snr0` is 0.6 to 1.3 at that field, with a
range of 0.4 to 2.3 over people and contrasts; it rests on literature T1, T2 and proton density.
Another 47 mT scanner, with a phantom, gave about 0.1: measure your own.
`snr_presets` holds four values, each fitted with this simulator to one kind of scan of one scanner, so each has in it what the
simulator leaves out of that scan. `ScannerCondition(0.047, 1, coil_seed=0, **snr_preset("halbach_47mt_head"))` takes one.

| `SNR_PRESETS` | `snr0` | at | Status | Stands on |
|---|---|---|---|---|
| `default` | 12 | 3 T | assumption | nothing; it stays the default |
| `halbach_47mt_phantom` | 0.18 | 47 mT | derived | one coil, liquids whose T1 and T2 were fitted |
| `halbach_47mt_head` | 0.50 | 47 mT | derived | one head coil, T1-weighted scans, literature T1 and T2 |
| `permanent_0t3_head` | 4.4 | 0.3 T | derived | best of 4 coils, from repeats |
| `clinical_3t_phantom` | 32.8 | 3 T | derived | combined image of a phantom; the coil is not known |

Measured SNR above 3 T rises faster: by 3.10 from 3 to 7 T, about `B^1.65` in all, in Pohmann et al. 2016 (10.1002/mrm.25677,
abstract read). `snr_exponent=1.65` takes that power above 3 T; it is off by default and changes nothing at or below 3 T.

`scan` has `field_drift` and `gradient_scale_error` too. Not in the closed form: motion, T2*, eddy currents, gradient delay and concomitant
fields; `play` has them (below), `scan_volume` has all but T2* for a gradient echo, and `scan`
refuses them by name. Both take [diffusion tensors](patient-structure.md#crossing-fibres-kurtosis-and-restriction-tissue_fibres)
in `maps.diffusion`. Magnetisation transfer, exchange, perfusion, moving blood and motion while a line is read are
[`play(physics=)`](spin-physics.md); `scan` has none of them.

## Thick slices

`tissue_maps.slab(layers)` makes one thick slice of several thin ones. `scan` images each layer and
averages the signals, as a voxel does, with the noise of one acquisition. The slab's own maps are the
averages with PD as weight, which is not the same: an ADC read from the averaged signals lies below the
averaged ADC wherever fluid is in the voxel. `play` takes the layers one at a time.

## The converter

`ScannerCondition(digitiser=Digitiser(bits=16, fill=0.8, oversampling=1))` rounds and clips the noisy
samples as the receiver's analogue-to-digital converter. The gain is common to the coils and puts the
largest component of the scan at `fill` of the full scale; above 1 it clips. Averaging `oversampling`
conversions divides the step by its square root where the noise spans at least half a step; below that,
averaging gains nothing. `result.digitised` holds the full scale, the step, the noise in steps
and the share clipped.

| Option, off by default | Model |
|---|---|
| `gain="per_coil"` | each coil has the gain of its own largest component, undone in the samples; `full_scale` and `lsb` have one value per coil |
| `coil_gain` | one factor per coil that stays in the samples, real or complex |
| `cubic` | the converter delivers `v + cubic v^3 / full_scale^2`, after an input beyond the full scale has saturated: a tone at the full scale gets a third harmonic of `cubic / 4` |
| `clock_jitter_ps`, `carrier_mhz`, `jitter_seed` | a random phase per sample of `2 pi f sigma / sqrt(oversampling)`, common to all coils, of a converter that samples the carrier itself |

The jitter is white; the slow phase noise of an oscillator is left out. Give each acquisition its own `jitter_seed`.

## Correlated noise and coupled coils (`reception`)

`ScannerCondition(noise_covariance=rows, coil_coupling=rows)`, one row a coil, entries as numbers or `[real, imaginary]`. With the
noise-free samples `S` and the white noise `n` a scan returns `C (S + L n)`, `L L^H` the covariance and `C` the coupling. The
covariance needs a mean diagonal of 1, so that `snr0` keeps its meaning. `noise_std` stays that of `n`; `reception` of the
result has both matrices and the covariance that is received, `C L L^H C^H`. The maps that `scan` returns and those of
`object_coils` have the coupling in them; do not pass these back as `coil_maps` of a scanner that couples them again. Both matrices
are inputs: nothing derives them from the coils. `scan`, `play`, `play_volume` and `scan_volume` serve them, all else refuses them by name.

## The receive band, interference and the echo

Three more fields of `ScannerCondition`, None by default, which the same four scans serve and all others refuse by name. `reception` of the
result holds what was given and drawn. The receiver is followed through the file: a readout has the time and the phase that it was played with
(`readout_clock`).

```python
band = ReceiveBand(coil_q=100, detuning_hz=2000, filter_hz=36e3)
hum = Interference(1, mains_lines(4000.0, 2.0, mains_hz=60.0), Spikes(per_second=0.5, strength=100.0))
scanner = ScannerCondition(0.047, 1, coil_seed=0, receive_band=band, interference=hum, echo=EchoError((5, 0, 0), phase_seed=1))
```

| Field | Model | Assumed or left out |
|---|---|---|
| `receive_band` | the noise passes the response of a tuned coil, `1 / (1 - 2 i Q (f - d) / f0)`, times a Butterworth filter of `filter_order`; its power stays that of `snr0`. With `signal=True` the signal passes it too, 1 on resonance, and the image is shaded along the readout | one response for all coils; the noise of a readout is independent of the next. Q 100 at 47 mT halves the power 10 kHz off. The filter rings at the ends of a readout as it does on a scanner that starts sampling with an empty filter |
| `interference` lines | a tone each, `strength` over the rms of the complex noise, with a drift and a factor per coil. `phase="scan"` runs through the scan, `"shot"` draws a phase for each excitation | constant in strength; added as received, not passed through the band; a tone outside the band is refused, where a real filter would let a remainder fold |
| `interference` spikes | single samples at a rate, of one strength and any phase | one sample long |
| `echo` | the echo comes `shift` samples late along x, y, z, and the scan (`per_repeat`: each repeat) has a random phase | a shift is a phase of the coils: a layer turns as a whole, and the time that a late window also adds is left out |

A tone lies in the image at its frequency over the bandwidth of a pixel, and along phase at what is left of its turns in a TR; one that
starts anew each shot is a streak. All strengths are inputs. The phase slopes seen on scanners of 0.05 to 0.3 T, 0.08 to 0.29 rad/mm, are
shifts of 3 to 11 samples at 240 mm; their cause was not separated.

## Prescan (`prescan`)

`prescan(scanner, maps, matrix, Prescan(shim_order=2, calibrate_flip=True, ...))` returns the scanner as it is after its
adjustments, and what was set. The shim is the least-squares fit of the harmonics up to the order to the field over the object,
of the magnet and of the tissue together, with a noise of the field map (`map_error_hz`) and a limit per shim (`max_shim_hz`).
The flip angle is set on the mean transmit field over the object, off by `flip_error`; `gain_error` moves the `fill` of the
digitiser. `patient_b0` shims the patient's own field by default: give it `shim=0` to leave that to the prescan. Left out: iterations, and shims that change from slice to slice (run it once per slice).


## Any sequence: `play`

`scan` is the closed form of one spin echo. `play` takes any text `.seq`: gradient echo, inversion
recovery, fast spin echo, echo planar, balanced or fingerprinting trains.

```python
from spectramr_io import scanner_fields as sf
from spectramr_io.scanner_twin import ScannerCondition, play

where = sf.positions(cells=(256, 256), matrix=(128, 128), fov_mm=(224.0, 224.0))
scanner = ScannerCondition(
    0.05, 1, coil_seed=None,
    coil_maps=sf.coil_maps(where, [sf.solenoid(20, length_mm=220, radius_mm=130)],
                           field_t=0.05, b0_axis="x"),
    b0_hz=sf.b0_harmonics(where, {"x2-y2": 400.0, "z2": 250.0}, radius_mm=100.0),
    b0_axis="x", concomitant=True)
out = play(read_pulseq("tse.seq"), maps, scanner, matrix=(128, 128), noise_seed=1)
```

It is an extended phase graph. A state carries the gradient moment `(kx, ky, kz)` and the net
dephasing time, so gradients, off-resonance and T2' follow from one rule, and each coherence has its
own diffusion weighting. `out.signal` is `(coil, sample)` in play order with the trajectory `out.k`;
nothing is assumed Cartesian. States below `min_amplitude` are left out and `out.dropped` reports
the largest of them.

| Input | Where |
|---|---|
| B0 strength and direction | `field_t`, `b0_axis` (`"z"` in a solenoid, `"x"` or `"y"` across the bore) |
| B0 inhomogeneity | `b0_hz`, a number or a map; `scanner_fields.b0_harmonics` makes one, `halbach_magnet` that of a low-field magnet |
| B1+ | `b1_scale`, a number or a map |
| B1- | `coil_maps`, or `coil_seed`; `scanner_fields.coil_maps` makes them from wire loops |
| Concomitant fields | `concomitant=True`: the exact field magnitude, without expansion in 1 / B0 |
| T2* | `t2_prime_ms`, a map, or the [R2' of the patient's tissue](patient-twin.md#t2-of-the-tissue-tissue_dephasing); `b0_spread_hz` of the scanner, the field's change across a voxel |
| Gradients, pulses, readouts | the `.seq` file |

Limits:

* By default a pulse is one rotation at its centre, and a frequency offset, an adiabatic or a multiband pulse is
  refused by name; [`pulses=FullPulses()`](#rf-pulses-in-full-pulsesfullpulses) plays them. A fat saturation pulse is given as a [`FatPulse`](#a-fat-pulse-with-a-bandwidth).
* Without `slice_profile` the slice is excited uniformly; a crusher that is not a whole number of
  turns across it leaks as the sinc of a box.
* `scanner_fields.coil_maps` is quasi-static and refuses fields above 1.5 T. Pass the maps of an
  electromagnetic solver there ([`solver_maps`](#maps-of-an-electromagnetic-solver-solver_maps) reads them), or the synthetic `dielectric_maps`.
* Concomitant fields assume a gradient coil symmetric about B0, and hold the gradient over 8 samples
  when it changes during a readout.
* Without `physics=` there is no perfusion, magnetisation transfer, exchange or motion within a readout; [spin-physics.md](spin-physics.md) has them.
  Flowing blood is `maps.flow` ([patient-twin.md](patient-twin.md#flowing-blood-blood_flow)), in a volume `flow=` ([below](#flowing-blood-in-a-volume)).

Cost grows with cells x samples x states. A 4-coil scan of 128 x 128 on a V100 takes 0.1 s
for echo planar, 0.2 s for a gradient echo and 1.8 s for a fast spin echo of 8 echoes. Cells, lines and samples all grow with the matrix, so twice the
matrix takes up to 16 times as long: on 4 cores of 2016 the gradient echo takes 0.1, 1.2 and 42 s at 64, 128 and 288 squared.
[`method="tissues"`](#methodtissues-a-patient-of-a-few-tissues) takes 1.3 s at 288.

On CUDA the readouts are matrix products of cells times lines and samples times cells. When the lines of all cells outgrow the
128 MB kept for them, the play goes through the cells in shares and adds their samples up in double precision. A hip of 4 cells per
voxel, one core and 4 coils, on a P100:

| Matrix | `"cells"`, s | all cells at once, s | `"tissues"`, s |
|---|---|---|---|
| 64 | 0.005 | 0.006 | 0.03 |
| 128 | 0.02 | 0.03 | 0.05 |
| 192 | 0.08 | 0.15 | 0.06 |
| 288 | 0.38 | 1.2 | 0.10 |
| 416 | 1.1 | 12.4 | 0.16 |
| 512 | 2.4 | 55 | 0.25 |

So `"tissues"` pays from about 192 squared, and at 512 it is 10 times as fast; its samples are within `4e-5` of the largest one of
`"cells"` here.

### RF pulses in full: `pulses=FullPulses()`

`play(..., pulses=FullPulses())` and `play_volume(..., pulses=FullPulses())` give every cell the rotation that the samples of
each pulse make at its own frequency (chemical shift, B0, the gradients under the pulse), place and B1. The default is `None`:
hard pulses, with the bits they had.

| Served then | How |
|---|---|
| A slice off the centre | the frequency offset of the pulse; `slice_offset_mm` of the [writers](#writing-sequences). The maps lie at `offset_mm` |
| A shifted field of view | the frequency offset of the ADC, whose phase counts from the start of the event; `read_offset_mm` of the writers |
| Pulses under any gradient | constant or not, along any axis |
| Multiband with CAIPI | `rf_design.multiband(pulse, offsets, schroeder_phases(n) + caipi_phases(n, shift, shot))` |
| Adiabatic pulses | `rf_design.adiabatic_pulse` |
| Several transmit channels | `FullPulses(transmit=TransmitArray(maps, weights, waves))`: a B1+ map per channel with a static shim, and a waveform per channel where `waves` gives one |
| Cross-talk and slice order | a `multislice_*` sequence through a stack of thin layers with `play_volume(matrix=(1, ny, nx))`: every pulse acts on every layer |
| Distortion across the slice | the same stack with the field of each layer: a spin off by `f` is excited where `gz z = -f`, next to metal too |

Method. The samples of a pulse are multiplied as spinors, and the free precession up to its centre and on from there, which the
engine plays, is divided out. Under a constant gradient what is left depends on frequency and B1 alone: it is computed once per
different pulse on a grid of both and interpolated by cubics. The grid is refined until the error of the spinor on 512 points
between its nodes is below `tolerance` (`1e-3`); where that takes too many nodes, and under a gradient that changes, every cell
is stepped. On 20,000 random cells the first grid was off by `1.3e-5` for a sinc of 90 degrees, `2.8e-5` for one of 180, `2.1e-4` for a two-band
refocusing pulse and `3.4e-3` for a hyperbolic secant, which is refined.

Limits:

* Relaxation, diffusion and concomitant fields act as if the pulse were at its centre. A play is refused when
  that puts the magnetisation on resonance off by more than `relaxation_bound` (`0.05` of the equilibrium, an assumption),
  averaged over the tissues by density. A hyperbolic secant of 10 ms is off by 0.03 at T2 80 ms and by 0.11 at 20 ms.
* The gradients under a pulse are those of the file: gradient delays, eddy currents and nonlinear gradients are refused by name, and
  so are `slice_profile`, `method="tissues"`, flowing blood, and a `TransmitArray` under a moving object.
* `slice_bins` (45) over `slice_extent` (3) slice thicknesses must resolve the turns of crushers and spoilers. With 15 bins a
  spoiler of 6 turns per slice left 2 % of the signal; with 45 bins under 0.2 %. A slice that the off-resonance moves out of the extent is lost.
* The phases of the file, of RF pulses and of the receiver, enter with their sign reversed, in hard pulses as in full ones: a proton precesses
  clockwise, so a phase that rises follows a spin of positive frequency, whose own phase falls in `out.signal`.
  [`spectroscopy`](nuclei-and-spectra.md) keeps the sign of an NMR display, where a positive frequency is a rising phase. No function takes data
  from one to the other; to compare them yourself, take the conjugate of the decay of each voxel, not of k-space, whose encoding has one sign in both.
* Up to 0.1.1 hard pulses took those phases as written, so scans with RF spoiling differ from older ones. For a head of 64 x 64 at 1.5 T with patient B0,
  TE 4 ms, at the smallest and the largest of flip 10, 25 and 60 degrees and TR 10 and 60 ms, in % of the rms and, after the stroke, of the peak:

  | dummies | image magnitude | k-space magnitude |
  |---|---|---|
  | 2000 (TR 10 ms), 400 (TR 60 ms) | 0.6 to 3.4 / 1.2 to 9.6 | 1.1 to 10.3 / 0.4 to 8.3 |
  | 100 | 0.6 to 33 / 1.6 to 37 | 1.4 to 22 / 0.4 to 43 |
  | 4 | 0.8 to 42 / 2.2 to 79 | 2.9 to 36 / 0.5 to 13 |

  Flip 60 with TR 10 ms moves images most. One tissue in one field keeps its magnitude at the centre of every line, at any offset, and only its phase changes.
* An ADC phase shape is refused, and so is a frequency offset for an ADC of one sample.

Cost on a V100 (128 x 128, 4 coils, 2 x 2 cells per voxel, graded B1 and B0): every bin is a run of its own, and no two cells
share their amplitudes.

| | hard, uniform | hard, `bloch`, 15 bins | full, 15 bins | full, 45 bins |
|---|---|---|---|---|
| Gradient echo | 0.04 s | 0.18 s | 1.0 s | 2.6 s |
| Fast spin echo, 8 echoes | 0.04 s | 0.6 s | 4.0 s | 12.7 s |

### `method="tissues"`: a patient of a few tissues

`play(..., method="tissues")` and `play_volume(..., method="tissues")` follow the states once per
distinct tissue (T1, T2, ADC and flip angle, at most 64) instead of in every cell. The amplitudes come
from the phase graph on the host; the cells are then summed by a non-uniform transform of a few
images that span what the readouts see (decay, off-resonance and coils), so gradient errors and motion
move the samples of that transform and nothing else. The samples are those of the default
`method="cells"` within these limits, none of which `Played.fit_error` covers but the first:

* The expansion is fitted to `3e-5`, closer where that does not do, on some cells and checked on all of
  them. The cells it is fitted on cover the range of off-resonance, chemical shift, T2' and field spread, so a few unusual ones are
  among them. The check evaluates three samples of up to eight readouts, and with T2' or a field spread
  up to twelve around the instants where the static fields refocus, without the expansion in every
  occupied cell (of a readout of many coherences in a large volume the strongest, which stand for the rest),
  then four samples of every readout, and those of the echoes, in the 64 worst cells and in 192 random
  ones. What
  the coherences leave in a cell is added by phase and the cells by size, so for the samples checked it
  bounds the error whatever the phases are; for the random cells it is an estimate. Where it is worst
  is fitted too, at most eight times. `Played.fit_error` is that bound over the largest sample. It is
  at most `1e-3` (`5e-4` before the last fit), or the play is refused. It is held against the largest sample
  of the play, so it says little about a weak readout: of 40 gradient echoes, the last, `2.2e-4` of the
  largest, was off by `3.3e-2` of itself with `fit_error` at `1.3e-4`. It is the error of the fit, at the
  samples checked, and not that of the play: the points below, the states under `min_amplitude` and
  what the model leaves out come on top.
* States under `min_amplitude` are left out in both methods, but not the same ones: `"cells"` weighs them
  after the errors of the scanner have set them apart, `"tissues"` before. With eddy currents the two
  differed by `1.3e-3` of the largest sample at `min_amplitude=1e-3` where `fit_error` was `2.2e-4`; a
  smaller `min_amplitude` brings them together.
* Coherences that motion or gradient errors set apart are kept apart until an amplitude would be put
  wrong by `2e-6` of the equilibrium. `Played.merged` is the largest such product of amplitude and radians.
* A coherence whose k-space place lies exactly half a cycle per cell out is kept or dropped by rounding, in
  both methods. After a change of pose one sample may differ by `9e-4` of the largest for that reason (120 Hz
  of off-resonance, unspoiled gradient echo).
* Gradient moments are in closed form. The default cuts an eddy-current waveform into linear pieces, so
  the two differ more at large b: up to `9e-4` of the largest sample at b = 1000 s/mm^2, which a finer cut of `"cells"` takes to
  `6e-5`.

With eddy currents and transverse states that no gradient spoils (balanced SSFP, unspoiled gradient echo)
or long echo trains with refocusing below 180 degrees there is no reference at ordinary train lengths:
`"cells"` needs more than its 4096 states there. On
trains of 4 to 6 readouts the two differ by up to `2e-4` with `eddy_merge_per_m=1e-3` in `"cells"`, `6e-4` with its
default and `2e-2` with 1.0.

Largest difference over the largest sample in 73 plays of 8 heads, 128 x 128, 4 coils, V100: `3e-5` without
errors, `1e-4` with delay, eddy currents and a movement, and `9e-4` at b = 1000 s/mm^2. On 900 heads with
a random hot or cold spot (30 to 800 Hz, 0.4 to 4 cells wide; 16 and 32 lines; echo planar, balanced SSFP, gradient
echo, fast spin echo, inversion recovery) it was `2e-4`, and none was refused. With a pose per excitation at
a short TR the difference reaches `8e-4`, and `"cells"` is faster. Five contrasts of a head with errors, TR 500 to
4000 ms, take 0.8 s where `"cells"` takes 9.4 s; plays of several contrasts may run in threads, with the
same samples.

`threads` sets those of the coil maps and the noise; the states are followed by one thread and the sum
is torch's. `eddy_merge_per_m` is a setting of `"cells"` and any but the default is refused with eddy currents.

Concomitant fields, nonlinear gradients, a slice profile that is not symmetric about the slice, a B1 map
under a moving object, a slice profile with kz changing during a readout (eddy currents) and more than 64 tissues (a graded B1 map gives one per cell) are refused by name.

On CUDA cells of equal T1, T2, ADC and B1 have the same states and are followed once, unless motion, a
nonlinear gradient or concomitant fields tell them apart. The readouts are matrix products: the lines of
one waveform differ by their signal at the first sample only, so `coils times cells` meets `cells times
lines`. The products are of doubles and are tested against the sum over the cells for every sample, within
5e-7 of the largest sample.

The engine is tested against the sum of single spins on random pulse trains, the library's fast
spin echo kernel and the closed form of `scan`. The errors are tested against the linear phase of a
translation, the scan of rotated maps, single spins carried across changes of pose, `gamma G`
times a delay, the analytic trajectory of one eddy term, the profile of a rectangular pulse and,
for volumes, a float64 sum over the cells.

Time on one V100 (128 x 128, 4 coils, 256 x 256 cells), relative to the same scan without errors:

| Effect | gradient echo | fast spin echo (8 echoes) | echo planar |
|---|---|---|---|
| none | 0.22 s | 1.6 s | 0.10 s |
| gradient delay, fat suppression | 1.0 | 1.0 | 1.0 |
| motion, a pose per excitation | 1.3 | 1.0 | 1.1 |
| eddy currents (1 %, 1 ms) | 1.4 | see below | 1.1 |

On a V100 (128 x 128, 4 coils; slice-selective gradient echo 0.41 s), a `bloch` slice profile of
15 bins costs 3.6 s (8.8 times) and of 9 bins 3.5 s: bins on both sides of the centre share their
amplitudes and all are summed before one readout, so the cost is that of the propagation. A volume
costs its layers times one layer (128 x 128 x 32 gradient echo by `play_volume`: 430 s). Eight
dielectric coil maps on 256 x 256 cells take 0.03 s.

A long echo train with eddy currents needs more than the 4096 states of the phase graph at the
default settings and is refused. With `min_amplitude=1e-3` it plays at 1.4 times the plain scan's
default-setting time (`eddy_merge_per_m=1.0`) or 1.7 times (0.5), against 0.4 for the same settings
without errors.

`scanner_states.play_states(seq, states, scanner, matrix=...)` plays many states of one slice, such as the phases of a
heart, together: `signal` is `(state, coil, sample)`, without noise. The coherences are followed once, one set of images is
fitted to every pair of a place and a material that some state holds, and coherences of one readout on one line share
their transform. On a P100, balanced SSFP of 128 x 128 with 8 coils takes 0.4 s for one state and 0.7 s for 36; one
by one they take 0.65 s each by tissue and 3.8 s by cell. The samples agree with those of the cells to 6e-5. An eddy current bends the lines and is slower.
Refused: flowing blood, slabs, a converter.

`scanner_running.play_running(seq, states, scanner, matrix=...)` gives the lines of a Cartesian gradient echo or balanced
sequence that has run for long, `(state, coil, line, sample)`: the exact steady state of every cell, without playing the
pulses that lead to it. With `start=` it adds the first readouts, on the way there. See the cine in `docs/patient-twin.md`.

## Scanner errors

`ScannerCondition(errors=ScannerErrors(...))` adds what the reconstruction does not know. `play`
and `play_volume` return the nominal trajectory in `k` (and the played one in `k_played`), so a
reconstruction on `k` shows the error as an artefact. All values are inputs and assumptions; none
is measured here.

```python
from spectramr_io.scanner_errors import Motion, ScannerErrors, excitations

t = excitations(seq)                       # one pose per excitation
errors = ScannerErrors(
    gradient_delay_us=(2.0, 1.0, 0.0),     # x, y, z against RF and ADC
    eddy=((0.01, 1.0),),                   # (amplitude, tau in ms)
    motion=Motion(translation_mm, rotation_deg),   # (t, 3) each
    slice_profile="bloch",                 # "uniform", "small_tip" or "bloch"
    fat_suppression=0.9,
    gradient_nonlinearity=GradientNonlinearity(x={"x3-3xy2": 2.0}, radius_mm=100.0))
```

| Error | Model | Assumed or left out |
|---|---|---|
| Gradient delay | the played waveform of an axis is shifted in time | one delay per axis, constant |
| Eddy currents | `G' = G - sum a int dG/dt exp(-(t - t')/tau) dt'`, cut into linear pieces of `tau / 24` | the same on every axis; cross terms and the B0 term are the next two rows. Coherences whose moments differ by less than `eddy_merge_per_m` (0.05 cycles/m) are one |
| Eddy cross terms, `scan_volume` only | `eddy_cross=((from, to, amplitude, tau_ms),)`: the lag of one axis taken off another, in the convention of `eddy` | not with concomitant fields or in a spin echo |
| Gradient gain | `gradient_scale_error=(x, y, z)`, relative: the whole waveform of an axis is stronger or weaker, slice selection and diffusion included. Served by `scan`, `play`, `play_volume`, `scan_volume`; `gradient_gain` of the result holds it | constant in time; the RF pulses stay |
| Eddy B0 term, `scan_volume` only | `eddy_b0=((axis, mm, tau_ms),)`: a uniform frequency, as if the isocentre of that axis lay `mm` away for the lag | not in a spin echo |
| Field drift, `scan_volume` and `scan` | `field_drift=FieldDrift(hz_per_s, settling)`: a uniform frequency by the time of each excitation | held within a readout; not with flowing blood |
| Motion | rigid, one pose per excitation; `R = Rz Ry Rx` about the isocentre, then the shift. B0, B1 and coils stay with the scanner and are interpolated at the moved positions (bilinear, trilinear in a volume; edges held). Coherences keep the phase they have when the pose changes, and a cell turns with the object: its response (the band of the cell grid, the sinc of the slice) follows from the wavevector a coherence has written in the object, earlier poses included | the object is still within an excitation's readout train; a susceptibility field moves with the head only if `carry_b0` gave it to the tissue ([below](#what-moves-with-the-patient)) |
| Slice profile | the flip angle across the slice from the RF samples and the z gradient under them: `small_tip` is their Fourier transform, `bloch` the rotation angle of the product of rotations (Cayley-Klein). The sign of side lobes is kept, a residual phase is not. Integrated in `slice_bins` bins over `slice_extent` thicknesses | computed at nominal B1; tissue uniform through the slice; off-resonance does not shift the slice |
| Gradient nonlinearity | per gradient axis, millimetres of each real solid harmonic (`scanner_fields.HARMONICS`, up to order 3) at `radius_mm`: a spin is encoded at its position plus that, and its b value is the b tensor weighed by `J J^T` of the mapping | coefficients constant in time; the excited slice stays flat, the band limit and slab sinc stay nominal |
| Fat suppression | a number: proton density of cells below -1 ppm times `1 - fat_suppression`. A `FatPulse`: [below](#a-fat-pulse-with-a-bandwidth) | with a number no pulse, recovery or water loss |

In 2-D, translation along z and rotation about x or y are refused: a slice cannot leave its plane.
A pose change and gradient errors make the phase graph larger. Under a rotation a state is one per way
through the poses, as far as the ways differ by more than half of `min_amplitude` in what a cell returns.
`Played.states` then counts those ways, of the coherences some readout sees, and can be below the count
at rest (balanced SSFP: 53 against 155).

The ways that are played as one are an error of their own, for which `Played.merged` gives the largest
single one and `Played.dropped` the largest amplitude left out. Neither bounds a sample, in which many add
up. In an unspoiled gradient echo (16 lines, TR 8 ms, 60 degrees) the default `min_amplitude=1e-4` was off
by `3.7e-4` of the largest sample after one turn of 20 degrees, `4e-3` of the largest of a weak readout,
with `merged` at `5e-5`; `1e-3` was off by `1.6e-3` and `1.2e-2`. A smaller `min_amplitude` lowers it.

It also costs more, as the states multiply with the turns. `min_amplitude` bounds them: over 4096 in the
sequence itself or 65536 ways are refused, but below that the memory grows with states times cells. On
CUDA the amplitudes take 48 bytes per occupied cell and state that leads to a readout (9651 of the 21787 below),
and a play for which the device has no room goes through its cells in shares that fit, one after the other: the samples then differ by
rounding (tested to `1e-6`). It need not cost time: a brain of 256 x 256 with 1395 states took 27 s and 5.8 GiB at once on a P100, 22 s and 2.7 GiB with a limit of 3 GiB, and
18 s and 1.2 GiB with one of 1.5 GiB. It is refused, with the states, the cells and the GiB, only when 256 cells do
not fit. On the CPU they take up to 0.1 MB per such state and thread. `play_memory.play_memory(gib)` sets a limit for the amplitudes and the workspace of every play by cells within it, on both:

```python
from spectramr_io.play_memory import play_memory

with play_memory(4.0):  # GiB; None is automatic
    out = play(seq, maps, scanner, matrix=(256, 256))
```

The CPU then takes fewer threads, with the same bits. A 64 x 64 unspoiled gradient echo (128 x 128 cells) that turns at every excitation took, on a V100
and on 4 CPU threads:

| `min_amplitude` | `states` | V100 | CPU |
|---|---|---|---|
| `1e-4` | 567 | 1.7 s, 0.4 GiB | 12 s |
| `1e-6` | 21787 | 30 s, 7.6 GiB | 345 s, 2.6 GB |

`scan` serves fat suppression, a slice profile, a field drift and a gradient gain.

`scanner_session.session(scanner, times_h, SessionDrift(ppm_per_hour, ppm_walk, gain_per_hour, gain_walk, seed))` gives the scanner as it is at
each scan of a session: a uniform field and a gradient gain that drift by the hour and walk at random. All rates are inputs. A permanent magnet at 49 mT was seen
to move by hundreds of ppm between the scans of a day, more than a readout of a few hundred Hz per pixel hides. A scanner that finds its frequency before each scan is
`prescan` of each with `shim_order=0`. Left out: a shape of the field that changes.

### A fat pulse with a bandwidth

`fat_suppression=0.9` is ideal: it finds fat wherever the field is. A `FatPulse` in its place is played on every cell:

```python
from spectramr_io.fat_pulse import FatPulse

errors = ScannerErrors(fat_suppression=FatPulse(every_ms=70.0))
```

The defaults are the pulse of the spin-echo EPI example of PyPulseq (10.21105/joss.01725), written for 2.89 T: a Gaussian
`exp(-pi (bandwidth t)^2)` of 8 ms and 110 degrees at -3.45 ppm, as wide as the shift of fat (`bandwidth_hz=None`). Its spoiler, 10000
cycles/m at 32 mT/m and 130 T/m/s, lasts 7.6 ms; `delay_ms=9` adds half of a 3 ms excitation (ASSUMPTION). The Bloch equations of a cell see the chemical shift,
the field of the tissue (`carry_b0`), the scanner's `b0_hz` and `b1_scale`. The longitudinal magnetisation that is left, over
that without the pulse, weighs the cell. It is negative where the pulse leaves the cell inverted.

For fat with a T1 of 380 ms and water with 1200 ms, both with a T2 of 70 ms:

| Left of the signal, 3 T | on resonance | off by 1.15 ppm | off by 2.3 ppm | off by 3.45 ppm |
|---|---|---|---|---|
| Fat, a pulse every 70 ms | -0.01 | 0.11 | 0.68 | 0.98 |
| Fat, one pulse from equilibrium | -0.28 | 0.37 | 0.93 | 1.00 |
| Water, a pulse every 70 ms, field towards fat | 0.93 | 0.41 | 0.04 | 0.00 |
| Water, one pulse from equilibrium, field towards fat | 1.00 | 0.92 | 0.36 | -0.31 |

* `every_ms=None` plays one pulse per excitation of the sequence, in the steady state of its TR, or from equilibrium if
  there is one excitation only, as in a single-shot EPI. A multi-slice scan plays the pulse, which selects no slice, before each slice: give
  its spacing as `every_ms`. The steady state is then that of the pulses alone, and the slice's own excitation multiplies it.
* At low field water and fat lie too close for 8 ms: at 0.3 T (44 Hz) one pulse leaves 0.17 of the water. Give a longer `pulse_ms`.
* The pulse is not in the `.seq` file and must fit between a readout and the next excitation, or the scan is refused.
  Inversion sequences are refused as well.
* Served by `scan`, `play`, `play_volume`, `scan_volume`, their flowing blood and `functional_series`. A cine, a running
  sequence, `scan_flows`, `play_flows` and the saturation scans refuse it and take a number.
* A patient that moves during the scan is served if the scanner's `b0_hz` and `b1_scale` are numbers; give the map to
  the tissue with `carry_b0`. In one pose throughout, a map of the scanner is taken where the cells lie.
* Cells that the pulse leaves inverted are played alone and subtracted, so such a scan is two plays.
* Left out: the spread of the field in a cell, water that a bound pool saturates, the time after a refocusing pulse in the
  steady state. Fat is one line unless you give it its spectrum (next section).

### The lines of fat (`fat_spectrum`)

Fat in the maps is one line, at the shift of methylene. `fat_spectrum` splits it:

```python
from spectramr_io.fat_spectrum import fat_lines, play_lines

scan(seq, fat_lines(maps), scanner, noise_seed=1)                         # one slice or a Slab
play_lines(seq, maps, scanner, matrix=(ny, nx), noise_seed=1)             # play
play_lines(seq, layers, scanner, run=play_volume, matrix=(nz, ny, nx), slab_mm=40.0, noise_seed=1)
```

| Line | ppm (water 4.7) | Share of the signal | Status | Left by the fat pulse above, every 70 ms, 3 T |
|---|---|---|---|---|
| methylene | 1.3 | 0.700 | derived | -0.01 |
| allylic | 2.1 | 0.120 | derived | 0.05 |
| methyl | 0.9 | 0.088 | derived | 0.00 |
| olefinic | 5.3 | 0.047 | assumption | 0.99 |
| glycerol | 4.2 | 0.039 | assumption | 0.93 |
| diallylic | 2.75 | 0.006 | source | 0.23 |

Shifts and ratios are those of liver fat in Hamilton et al. 2011 (10.1002/nbm.1622, abstract read), which gives 8.6 % of the fat
beside water; how that divides between 4.2 and 5.3 ppm is recalled. The pulse leaves 0.085 of such fat.

`fat_lines` returns a `Slab` with a layer per line, which `scan` and `play` add, `play_lines` the sum of one play per line (six in place of one)
with one noise and one converter. Neither changes what the maps are elsewhere: without a call fat stays one line. An ideal
`fat_suppression` number takes a share of all lines (`tissue_maps.fat_cells`), a `FatPulse` acts on each at its shift.
Left out: a T1 of each line, the coupling of the lines, and other fats than that of the liver; `FatLine` rows of your own replace the
table, with a `t2_ms` where a line has its own.

**Fat in a fast spin echo.** Refocusing pulses close together hold off the coupling, and part of the fat then decays slowly. One T2 cannot
give this. `lines=FAT_TRAIN` splits the fat in two parts at one shift, as measured in healthy fat under the skin with echoes 13.4 ms
apart at 1.5 T (Nikiforaki et al. 2020, 10.1186/s41747-020-00175-0, table 1):

| Part | Share | T2 |
|---|---|---|
| fast | 0.40 | 45 ms |
| slow | 0.60 | 191 ms |

`play_lines(seq, maps, scanner, matrix=(ny, nx), noise_seed=1, lines=FAT_TRAIN)` plays it.
At an echo time of 113 ms it leaves 0.36 of the fat; the single T2 of the tissue table, 48 ms at 3 T, leaves 0.10. That other spacings and fields
have the same parts is an assumption. Nothing turns it on by itself: fat keeps the T2 of the table.

### What moves with the patient

A map in `ScannerCondition` stays where it is. That is right for the magnet and its shim, not for the field that the
tissue makes itself. `carry_b0` gives that part to the tissue:

```python
from spectramr_io.patient_field import carry_b0
from spectramr_io.patient_susceptibility import patient_b0

tissue, shim = patient_b0(spec, **grid, parts=True)            # their sum is the field
maps, scanner = carry_b0(maps, tissue), replace(scanner, b0_hz=shim)
```

| Part | Really goes with | Here |
|---|---|---|
| Susceptibility of tissue and gas | the patient | with the scanner in `b0_hz`, with the patient by `carry_b0`; with the patient in `functional_series`, unless `field="scanner"` |
| Loss across a voxel, `b0_spread_hz` | the patient | the patient; refused with rigid motion in the closed form |
| Chemical shift, R2', flow, lesions | the patient | the patient |
| Magnet inhomogeneity and shim | the scanner | the scanner (`b0_hz`). `functional_series(field="head")` moves the whole map |
| Gradient nonlinearity, concomitant fields | the scanner | the scanner, taken at the place where the tissue is |
| Transmit field, `b1_scale` | mostly the patient at 3 T and above, whose body shapes it | the scanner (simplification) |
| Coil sensitivities | the coils; a coil on the chest rides on the breath | the scanner (simplification for such a coil) |

This holds for `play`, `play_volume` (both methods), `scan_volume`, their flowing blood and the poses of the
saturation scans, each compared with maps drawn moved (tests/test_patient_field.py). `carry_b0` takes the field to turn with
the patient: exact for shifts and for turns about the static field; after a nod the tissue's own field
changes too, which is left out. The field is kept beside the chemical shift, as `TissueMaps.b0_hz`, and joins it only in the
phase of a scan. What is fat is decided by the shift alone (`tissue_maps.fat_cells`), for the fat suppression and for
`tissue_pools`, however large the field.

How much it matters, simulated (three brains, 3 T, echo planar, TE 36 ms, tissue and gas in the map): a shift of 0.1 mm
changes the complex k-space by 3 to 4 %; leaving the field behind puts it off by a further 14 to 18 %.

## Volumes: `play_volume`

`scanner_volume.play_volume(seq, layers, scanner, matrix=(nz, ny, nx), slab_mm=..., noise_seed=...)`
plays a sequence whose z gradients encode through a stack of tissue maps. `layers` run along z, a
whole number per voxel; `b0_hz`, `b1_scale` and `t2_prime_ms` may be `(L, h, w)` and `coil_maps`
`(coil, L, h, w)`. Each layer is one run of the engine at its z, with the sinc of its thickness
along kz; layers do not interact. The result is scaled for an orthonormal 3-D transform. Tissue
is uniform in z within a layer, and the slab is excited uniformly unless a `slice_profile` is set.
`lines` samples some readouts only, without noise.

## Perfect spoiling: `read_pulseq(..., ideal_spoiling=True)`

A spin echo that leaves its phase encoding in place splits what is still transverse into a new state at
every line. At a TR far below the T2 of fluid (2.2 s) those states multiply: a 64 x 64 spin echo of TE
20 ms needs 113,574 of them at TR 200 ms and 28,973 at TR 500 ms (`min_amplitude=1e-4`; 14,650 and 2,727
at `1e-3`), and more than 4096 are refused.

A sequence read with `ideal_spoiling=True` (also `sequence_encoding.encode`) is played as if nothing
transverse were left when an excitation starts, on the CPU and CUDA and with both methods. It is an
assumption, which `seq.ideal_spoiling` records; no scanner does it. Refocusing pulses change nothing, so
the echoes of an imperfect one stay, and so does what it stored along z. The same spin echo then needs
fewer than 100 states. Off, every play is what it was to the bit.

Checked on 16 x 16 and 8 x 8 spin echoes (TE 20 ms, B1 0.8, 1 and 1.2; none, a gradient delay, a step
of 4 degrees and 3 mm, both), fluid in brain, relative L2 difference:

| TR | from a play whose spoilers all differ, so that no echo of an earlier excitation forms | from the sequence as written |
|---|---|---|
| 200 ms | up to 1.6e-3 | 0.33 to 0.70 |
| 300 ms | up to 8.6e-4 | 0.22 to 0.42 |
| 500 ms | up to 4.0e-4 | 0.14 to 0.18 |
| 1000 ms | up to 1.3e-5 | 0.07 to 0.09 |

The second column is the size of the assumption: equal spoilers refocus the signal of earlier lines into
later ones. At nominal B1 it is the closed form of `scan` to 1.2e-5. At another B1 the two differ (TR 200
ms, B1 0.8: 0.1 to 0.2; TR 2000 ms: 0.02), because `scan` also leaves out what a refocusing pulse stores
along z and the equal crushers of the next repetition bring back; with crushers that differ they agree to
1.5e-5 there too.

## Closed form of a spoiled acquisition

`scanner_closed.scan_volume` takes the arguments of `play_volume` for a Cartesian spin echo or
gradient echo with one readout per excitation: the magnetisation of each cell from the recursion of
its repetition, then a readout sum over x and one matrix transform each over y and z. `scan` uses
the same for a 2-D spin echo with a `slice_profile`, the bins summed before the transform.

It assumes that no transverse magnetisation reaches the next excitation. A sequence where more than
`exp(-TR/T2) = 0.1` of it survives is refused; `ideal_spoiling=True`, given to `scan_volume` or to `read_pulseq`
(the way for `scan`, which has no such argument), gives it the perfectly spoiled
signal, which neither `play` nor a scanner produces. A transient above 1e-3 of the steady state
(add dummies), preparation pulses (but the inversion of a fast spin echo), several readouts and
non-Cartesian lines are refused by name. What the closed form of a fast spin echo takes and refuses is under
[Fast spin echo](#fast-spin-echo).

| Against the engine | Difference (relative L2) |
|---|---|
| gradient echo volume, TR 60 s | below 1e-4 |
| `exp(-TR/T2)` up to 0.1 (TR 500 ms, T2 up to 200 ms) | up to 2.5e-3 |
| spin echo with a 45-bin `bloch` profile | below 5e-3 (15 engine bins: 4e-2) |

With `ideal_spoiling` and TR 10 ms the two differ by 9e-2 on the 48 x 48 x 8 brain below, with or
without errors: the engine keeps the transverse magnetisation that this option drops.

On a V100 `scan` of a 2-D spin echo with 15 bins takes 0.35 s (`play`: 0.77 s).

### Scanner errors, motion and concomitant fields of a volume

`scan_volume` takes `ScannerCondition.errors` and `concomitant` of a gradient echo; of a spin echo,
motion and the slice profile only. What a line sees of a cell is a linear phase, which a 3-D
non-uniform Fourier transform (`nufft_3d`) gives at the played `k`, times factors that change slowly
from line to line: coils and fields at the moved position, off-resonance since the excitation, the
displacement by nonlinear gradients, the concomitant phase. These factors are written as a sum of a
few terms (a skeleton of random and extreme lines and cells), so a scan costs one transform per term
and coil, whatever the number of poses. `Played.states` is the number of terms and `Played.dropped`
the relative error of the sum on lines and cells it was not chosen on.

Approximations:

* The sum is cut at a relative error of 3e-4 (`scanner_lines.TOLERANCE`). One that is off by more than
  ten times that elsewhere is chosen again on two and four times as many lines and cells, then refused.
  The error is relative to the whole scan, so a weak line at high k has a larger share of it.
* A line has the steady state of its own pose. The engine carries the magnetisation through the poses.
* The concomitant phase joins gradient samples that differ by less than 1 % of the largest gradient.
* A nonlinear gradient changes the encoding, not the small diffusion weighting of a gradient echo.

Relative L2 difference to `play_volume` (48 x 48 x 8, TR 20 s, so that the spoiling assumption does not
enter; "effect" is the difference to a scan without the error), and the time of a 128 x 128 x 32 scan
with 4 coils on a V100 (16 GB, median of 5 after a warm-up, at most 3.7 GB):

| Error | Effect at 3 T | Difference at 3 T | at 0.55 T | Terms | Time at 3 T |
|---|---|---|---|---|---|
| none | | 5e-7 | 4e-7 | 0 | 0.07 s |
| gradient delay 2, -1, 1.5 us | 0.10 | 1.0e-5 | 2.5e-5 | 5 | 0.07 s |
| eddy currents 1 % 30 ms, 0.5 % 2 ms | 0.19 | 1.3e-5 | 2.7e-5 | 5 | 0.49 s |
| one step of 3 mm and 3.7 degrees | 0.28 | 5.9e-5 | 3.2e-4 | 9 | 0.80 s |
| drift | 0.13 | 3.1e-4 | 8.7e-5 | 10 | 0.91 s |
| jitter, a pose per excitation | 0.06 | 3.4e-4 | 3.2e-4 | 25 | 1.9 s |
| nonlinearity, 1 to 2 mm at 100 mm | 0.10 | 3.7e-4 | 3.0e-4 | 50 | 0.71 s |
| concomitant fields | 2.6e-4 | 9.5e-5 | 1.5e-4 (effect 1.4e-3) | 10 | 0.25 s |
| delay, eddy, step, nonlinearity, concomitant | 0.39 | 7.5e-4 | 5.1e-4 | 75 | 7.6 s |

At 128 x 128 x 32 only the sum was checked, not the engine: on samples it was not chosen on it was off by
up to 4e-4, and by 1.8e-3 and 1.9e-3 in the two rows with nonlinear gradients.

At 3 T the concomitant phase is as small as the tolerance, so a third of it is error. The first scan
of a sequence with eddy currents takes about 1 s more, on the host. The engine needs minutes for such a
volume (above).

### Flowing blood in a volume

`scan_volume(..., flow=)` and `play_volume(..., flow=)` take a `volume_flow.VolumeFlow`, as
[`vessel_volume.vessel_flow`](patient-twin.md#vessels-through-a-slab-vessel_volume-volume_flow) makes it, for
a spoiled gradient echo. `scan_flows` and `play_flows` scan one stack with several flows, as the phases
of a beat, and share the object at rest. The scan is that of the object at rest plus the change of the
moving cells, each times `e exp(-2 pi i v . M1) - 1`: `M1` the first moment of the played gradients about
the excitation at **every sample** of the readout, phase and partition encoding included, and `e` the
inflow enhancement. `M1` grows along the readout as `k_x` times the time since the excitation, which
displaces blood along the readout by `v_x TE` from its place at the excitation. What is out of the field
of view along the readout by then gives no signal, and none comes in there from outside. `play_volume` needs more
plays for it, at most 1024 of the moving cells; use it for small matrices.

**Inflow.** Blood enters the slab at equilibrium, each streamline at its own place, and stays on it. With `D_n` the way of the
vessel's axis in the last `n` TR, over the waveform of the beat, a cell whose blood needs the way `x` from
the face of the slab saw `n` pulses where `D_n <= x < D_(n+1)`. Its magnetisation is that of a spoiled
gradient echo after `n` excitations, `Mss + (1 - Mss) (E1 cos a)^n`; the cell takes the mean over its
length on the path. For a slab of one layer this is the inflow of `blood_flow`. Blood whose path begins
inside the slab is in the steady state.

Assumed: a pulse every TR, between heart phases too; the slab excited uniformly; the flip angle and T1 of
a cell hold on its whole way; no mixing. A `b1_scale` that changes along the way therefore errs: rising
from 0.9 to 1.1 over 48 mm, the magnetisation at the far end is 5 % low at 60 cm/s and 18 % at 10 cm/s,
from 0.7 to 1.3 it is 14 % and 44 % low (TR 6.5 ms, 12 degrees, T1 1.7 s). A cell has the speed of its
centre, so in laminar flow the enhancement of cells at the wall is up to 70 % off that of their mean.
Not modelled: acceleration,
transverse magnetisation that moves on. Refused by name: spin echo and **fast spin echo**, whose refocusing
pulses act on blood that moved on, preparation pulses, balanced sequences, `motion`, `slice_profile`,
nonlinear gradients, a sequence whose slab (`FOV` in its definitions) is not the stack, and `flow` in
`scan_moving_volume`.

| Check | Difference |
|---|---|
| history against 200 000 spins followed one by one, constant and pulsatile | below 2e-3 |
| `Mss + (1 - Mss) (E1 cos a)^n` against the Bloch recursion, 400 pulses | 1e-12 |
| one layer against `play` with a `VelocityField`, the change by flow | below 2e-4 |
| `scan_volume` against `play_volume`, the change by flow | below 2e-5 |
| moving blood against a direct sum over cells with `M1` of every sample, both methods | below 1e-3 |
| flow of 0 against no flow | the same to the bit |

With a `digitiser` the range is set by the lines that are read, so a pattern without the centre of
k-space gives finer steps than the full scan.

### Fast spin echo

`scan_volume` also serves a CPMG train (`scanner_closed_echo`): per cell, an extended phase graph
of the excitation and every refocusing angle, scaled by `b1_scale`, with stimulated echoes, T1 and
T2 decay over the train, an optional inversion, and the steady state of the repetition. Each
`(ky, kz)` line takes the amplitude of the echo that read it, so the blurring of the T2 decay is in
the image. Longitudinal dephasing orders above zero do not carry over to the next repetition, which
matters below 180 degrees when T1 is not short against TR. Against `play_volume` with ideal spoiling (4
echoes 10 ms apart, T2 100 ms, uniform B1), the relative error of the k-space is:

| Refocusing angle | TR = T1 / 3 | TR = T1 | TR = 3 T1 | TR = 5 T1 |
| --- | --- | --- | --- | --- |
| 180 degrees | 2e-7 | 2e-7 | 2e-7 | 2e-7 |
| 150 degrees | 3e-3 | 7e-4 | 1e-5 | 6e-7 |
| 120 degrees | 6e-2 | 1.5e-2 | 3e-4 | 7e-6 |
| 90 degrees | 9e-2 | 2e-2 | 4e-4 | 2e-5 |

Use `play_volume` instead of `scan_volume` below about 150 degrees, by the angle or by `b1_scale`, when TR is shorter than
three times the longest T1 that matters.

`b0_hz`, `b1_scale`, `t2_prime_ms`, coils, `fat_suppression`, the digitiser, `lines` and a
breathing or beating patient (`scan_moving_volume`) apply. So do rigid motion from train to train, gradient delays and
eddy currents (`scanner_echo_lines`): what a gradient error leaves between two refocusing pulses gives every pathway of a cell
a phase of its own, and each shot is taken at its own steady state. Against `play_volume` (180 degrees, 4 echoes) the k-space
is within 1e-3 for each of them and all three together, where leaving them out costs 0.09 to 0.35. Refused by name: gradient nonlinearity,
a slab profile, concomitant fields, and motion within a train (the `physics=` option), all of which `play_volume` serves, and `eddy_cross`, `eddy_b0` and
`field_drift`, which no scan serves for a train. `scan` of a 2-D train is not served; use `play` or `scan_volume` with one
partition.

The default view order of `sequence_library`'s train: lines are ranked by their distance from the centre of
k-space, `ky` and `kz` each in units of its half width, and cut into `echo_train` groups of one line
per shot. The innermost group is read at echo `te_ms / echo_spacing_ms`, the next at its
neighbours, the earlier of two first. The effective echo time is therefore `te_ms`.

`view_order` picks the order: `radial`, the one above and the default, or `linear`,
which ranks the lines by signed `ky` (ties by `kz`) so that the echo number rises with `ky` and wraps
once. `radial` alternates echoes before and after `te_ms`, so with `te_ms` mid-train its T2 filter
steps up and down near the centre of k-space and leaves ripple in flat regions, which `linear`
reduces several fold. Filter alone, flat ellipsoid on 128 x 128 x 32, T2 80 ms, 150 degrees, 16
echoes of 8 ms (standard deviation over mean in the core, radial / linear): `te_ms` 32: 2.5 % /
0.6 %; 64: 5.5 % / 0.5 %; 96: 4.2 % / 0.7 %; 16 (second echo): 0.6 % / 0.9 %; 120: 1.9 % / 2.0 %.
What `linear` costs: the filter is one-sided along `ky`, so the complex image gets a quadrature part
(3 to 12 % of the real part there, under 1 % with `radial`) that a magnitude image folds into edges
along `ky`; the wrap is a step at high `ky`; and `te_ms` cannot be the first or last echo, where the
wrap would fall on the centre (refused). Use `radial` for a `te_ms` near either end of the train.
Both orders agree with `play_volume`.

A slice takes both orders too. Clinical scanners read their T2-weighted slices linearly: in public raw data of a 3 T brain
protocol (396 lines, echo 11 of 10.26 ms at the centre), the lines before and after the 18th differ by 9 % in amplitude and no
other neighbours do, which is the wrap of `linear` for a train of 22. The header names no train length; that 22 is
derived from the wrap. For protocols of 320 lines at 1.5 T the same test found no border above its noise.

The graph is not `kernels/epg.rs`, which serves one refocusing angle from equilibrium on the CPU.

Against `play_volume` on a 48 x 48 x 8 slab (V100, 2 coils, B0, B1 0.7 to 1.3, T2 60 to 110 ms,
TR 3 s, 16 echoes of 8 ms; relative L2 of k-space, of the root-sum-of-squares image):

| Train | k-space | image |
|---|---|---|
| 180 degrees | 5.8e-4 | 4.8e-4 |
| 150 degrees | 5.8e-4 | 4.3e-4 |
| variable, 90 to 130 degrees | 1.1e-3 | 1.0e-3 |
| 150 degrees, non-selective | 7.8e-4 | 5.7e-4 |
| 150 degrees, TI 2 s, TR 6 s | 6.1e-4 | 4.7e-4 |

The long-T2 case (fluid at TR a few seconds) needs `ideal_spoiling=True` and is not covered by the
table.

## Dielectric shading above 1.5 T: SYNTHETIC

`scanner_fields.dielectric_maps(where, n_coils, field_t=..., seed=...)` returns `(coil_maps,
b1_scale)`. It is **not a full-wave solution**: an infinite homogeneous lossy cylinder about z with
B0 along z, the ideal birdcage mode `|J0(k r)|` for transmit, and for receive pairs of axial
conductors expanded in the modes `J_m(k r)`. No surface reflections, tissue layers, shields, coil
resonance or variation along z. `k` follows from a mean brain permittivity and conductivity
(`BRAIN_DIELECTRIC`, status assumption). It reproduces the wavelength, central transmit
brightening and, as `k` goes to 0, the field of the bare wires.

### Water phantoms (`sphere_fields`)

In water the cylinder takes B1 to 0.2 at the rim of a 17 cm phantom at 3 T, which no phantom shows. `sphere_maps(where, coils, field_t=3.0, radius_mm=85.0)`
solves a homogeneous sphere instead: a uniform rotating transmit field and receive loops that face the centre (`loop_ring`). It solves Maxwell's equations inside and is continuous
at the surface; as `k` goes to 0 it is the field of the bare loops. B1 at the rim is then 0.5. Assumed: a wavelength in air that is long against the sphere, given currents,
relative permittivity 78 (`WATER_EPS_R`). Left out: the wall, the ends of a bottle that is no sphere, coils that couple. `k radius` above 8 is refused.

### Maps of an electromagnetic solver (`solver_maps`)

`solver_maps(path, where, field_t=7.0)` reads `(coil_maps, b1_scale)` from an `.npz` of `frequency_mhz`, `x_mm`, `y_mm`, `z_mm`, `b1_minus`
and, if there, `b1_plus`, and samples them at the cells. It refuses a file of another frequency, uneven axes, a volume that
does not cover the grid and values that are not finite. This is a reader, not a better model: the library holds no solved fields.

## The magnet of a low-field scanner (`halbach_magnet`)

`halbach_b0(where, HalbachMagnet(strength_spread=0.01, seed=1), field_t=0.047, b0_axis="x")` is the off-resonance in Hz of a discrete Halbach
array: the sum over all magnets as dipoles, 0 at the isocentre. Its size and the scatter of its magnets are assumptions. Without
a shim the map is what the array leaves; `prescan` shims it. `warmer_c` scales the whole field by -1400 ppm per degree, the value
for neodymium in Huang et al., ISMRM 2022, abstract 4374: 2.8 kHz per degree at 47 mT. `temperature_drift` gives the same as
a `FieldDrift`. The default array spans 12,000 ppm over a disc of 18 cm: its rings are all alike, where built magnets vary their
diameters to flatten the field.

`HalbachMagnet(shim=PassiveShim(...))` puts a tray of small magnets into the bore, as a built magnet has, fitted by regularised least squares to the array
over a sphere, none stronger than `largest`. The field stays one of dipoles: the tray takes off the low orders and the high ones remain, small at the centre and steep near the tray.
`SHIMMED_HEAD` leaves 170 ppm (standard deviation, linear terms removed) over a ball of 160 mm where the bare array leaves 4600; a map of a 49 mT scanner showed 172 over a
phantom. `largest` was chosen for that number; the tray itself is an assumption. Left out: diameters that vary, and magnets of different temperatures, which also change the shape of the map.

## Where the phase of an image comes from

`phase_budget(seq, maps, scanner, matrix=...)` gives the phase of every cell at one sample of a play as a sum: encoding, field of
the scanner, field of the tissue, concomitant field, pulses and receive coils. A positive frequency turns the phase down.
It refuses what it does not add up: `ScannerErrors`, flow, slabs and a second pulse before the sample that is not an echo.

`phase_phantom` is an object whose field is known without a convolution: `draw_inclusions(seed, fov_mm=...)` places balls and tubes
of susceptibility `chi_ppm` in a bath, and `phase_phantom(bath, inclusions, ..., field_t=...)` makes the maps. `acquire_phase(play, seq, maps,
scanner, ...)` plays the echoes of a `dixon` sequence and returns, on the image grid, the phase that the object and the scanner give each.
`separate_phase` finds both again from that k-space: the frequency between two echoes, whose smooth part counts as the scanner's.

`field_separation` goes the other way, from the images of one object on many scanners to its field in ppm:

| what is known of each scanner | function | what comes out |
|---|---|---|
| the phase it adds | `invariant_field` | the field in every voxel, and how alike the voxel is on all scanners once corrected |
| that its field lies in some smooth patterns | `separate_fields` | the field of the object without its part in those patterns, and that of each scanner with it |

The second cannot be made complete by more scanners: a smooth field in ppm of the object, taken from the shim of every scanner in
proportion to B0, gives the same data. A magnitude image alone holds neither field. Left out: motion, and the tilt of the object to
B0, which changes its field; both must be the same in all scans.

## Writing sequences

`spectramr_io.sequence_library.write_sequence(family, **options)` writes a signed 1.5.0 file of a
common family, which `play` and Pulseq interpreters read:

| Family | Options besides the geometry |
| --- | --- |
| `spin_echo` | those of `SpinEchoProtocol` |
| `gradient_echo` | `tr_ms`, `te_ms`, `flip_deg`, `dummies`; RF and gradient spoiled. `partitions` makes it 3-D, `slice_mm` then the slab |
| `phase_contrast` | those of `gradient_echo`, `venc_cm_s`, `venc_axis`, `venc_state`, `venc_reference`; [velocity encoding](patient-twin.md#phase-contrast) |
| `balanced_ssfp` | `tr_ms`, `flip_deg`, `dummies`; the echo is at TR / 2 |
| `inversion_recovery` | `tr_ms`, `te_ms`, `ti_ms`, `dummies` |
| `spin_echo_planar` | `te_ms`, `tr_ms`, `flip_deg` (90), `dummies`: an echo-planar train about the echo of a 180 at `te_ms / 2` |
| `fast_spin_echo` | `tr_ms`, `te_ms`, `echo_train`, `echo_spacing_ms`, `refocus_deg` (one angle or one per echo), `ti_ms`, `dummies`, `restore` (off; see below). `partitions` makes it 3-D as for `gradient_echo`, then `selective=False` drops the slab-select gradient |
| `echo_planar` | `tr_ms`, `te_ms`, `flip_deg`, `dummies` |
| `radial` | `tr_ms`, `te_ms`, `flip_deg`, `spokes`, `golden_angle`, `half_spokes`, `selective`, `rf_spoil_deg`, `dummies`; spoiled gradient echo |
| `multislice_gradient_echo`, `multislice_spin_echo` | `tr_ms`, `te_ms`, `slices`, `gap_mm`, `slice_order` (`interleaved`, `ascending`, `descending`), `dummies`: every slice once per repetition. `sequence_multislice.slice_of_readout` tells whose line a readout is |
| `spiral` | `tr_ms`, `te_ms`, `flip_deg`, `interleaves`, `edge_undersampling`, `rf_spoil_deg`, `dummies`; spoiled gradient echo |
| `multislice_echo_planar` | those of the two multislice families, `refocused` (a spin echo) and `flip_deg` |
| `mprage`, `mp2rage` | [inversion-prepared trains](#inversion-prepared-dixon-diffusion-and-stimulated-echoes) |
| `dixon`, `diffusion_echo_planar`, `steam` | the same section |
| `ultrashort_echo`, `zero_echo` | [echo times under a millisecond](#ultrashort-and-zero-echo-time) |
| `fingerprinting` | [lists of flip angles, TR and TE](#fingerprinting) |
| `pseudo_continuous_labelling`, `vessel_encoded_labelling`, `velocity_selective_labelling` | [labelled blood](#labelled-blood) |
| `late_gadolinium`, `molli` | [the heart](#the-heart) |

`fast_spin_echo(restore=True)` refocuses once more after the last readout and turns that echo back to z with a 90 degree pulse (fast recovery, driven equilibrium). Tissue has
little left to turn back; fluid has much, so at a TR of 4.5 s its signal rises from 2.2 to 3.3 times that of white matter. The train lasts one echo spacing longer. `play`,
`play_volume` and `scan_volume` serve it on both devices, and `contrast_signal.Contrast(..., restore=True)` holds the same steady state. A `FatPulse` refuses it.

The geometry is `matrix`, `fov_mm`, `slice_mm`, `dwell_us`, `pulse_ms`, the gradient limits, `slice_offset_mm` and
`read_offset_mm` (frequency offsets), and `excitation`, `refocusing` and `inversion`: pulses of [`rf_design`](rf-design.md) of
length `pulse_ms` in place of the sinc (all but `spin_echo` take the last five; its `pulse_ms` is 3). Offsets and designed pulses need [full pulses](#rf-pulses-in-full-pulsesfullpulses). An
option a family does not have is refused, and so is a timing the gradients cannot play. The refusal of a gradient echo, a spin echo or a
radial line names the least `te_ms` that plays: half a readout lasts `matrix dwell_us / 2`, 5.1 ms for 512 samples of 20 us, so many samples need a
longer echo time or a shorter `dwell_us` (more bandwidth, more noise).
A variable angle train is a list the caller chooses; no schedule is designed here. A 3-D file's
samples go on their grid with `sequence_encoding.volume_kspace`.

`write_sequence(family, limits=SequenceLimits(...))` refuses a file beyond limits of nerve stimulation or RF
([research estimates](sequence-safety.md#limits-for-a-sequence-of-the-library)).

`sequence_encoding.encode(text)` gives the k-space of each sample and the TE, TR, TI, flip angle and
echo train of any file. `played_kspace` places the samples of a Cartesian one on their grid.

```python
from spectramr_io.sequence_encoding import encode, played_kspace
from spectramr_io.sequence_library import write_sequence

flair = write_sequence(
    "fast_spin_echo", matrix=(128, 128), fov_mm=(224.0, 224.0), slice_mm=5.0,
    tr_ms=9000, te_ms=80, ti_ms=2300, echo_train=16, echo_spacing_ms=10,
)
code = encode(flair)
out = play(code.sequence, maps, scanner, matrix=(128, 128), noise_seed=1)
kspace, sampled = played_kspace(out.signal, code, (128, 128), (224.0, 224.0))
```

A file with several images labels its readouts, and `sequence_encoding.played_images(signal, code, matrix, fov_mm, label)`
returns `{value: (kspace, sampled)}`: `ECO` the echoes of `dixon`, `SET` the images of `mp2rage`, `late_gadolinium` and `molli` and
the two halves of `ultrashort_echo`, `SLC` the slice group of `multislice_echo_planar`, `REP` the frame of `fingerprinting`.

### Slices and pixels below a millimetre

No size is built in: patients and sequences take any `matrix`, `fov_mm` and `slice_mm`, and what limits them is the time the
gradients need. A slice of thickness `d` needs a moment of some `1 / d`, pixels of size `p` one of `1 / (2 p)`. The gradients
between a pulse and its readout last 1.5 ms, or as long as the largest of these moments needs, so a longer `te_ms` makes room.

| Scan within 40 mT/m and 150 T/m/s | Needs |
|---|---|
| Pixels of 0.3 mm, slice of 3 mm | nothing more |
| Pixels of 0.2 mm, slice of 3 mm | `te_ms` for a prephaser of 1.8 ms |
| A single slice of 1.2 mm | nothing more (pulse of 2 ms) |
| A single slice of 0.5 mm | `pulse_ms` of 5 or more, and a prephaser of 2.7 ms |
| A volume of partitions of 0.35 to 1 mm (`partitions`) | nothing more: the slab is thick |

`snr0` holds for 1 mm^3, so small voxels are as noisy as they should be: 0.5 mm cubes have an eighth of the signal to noise.
Finer cells sharpen the borders of organs, vessels and lesions; tissue inside an organ gets no more structure than its
`details` and textures draw. A lone slice of a patient has no extent through the plane, so its thickness sets noise and
gradients but not partial volume: use `render_volume` for that.

### Fewer lines and several slices at a time

Every Cartesian family but `spin_echo` takes:

* `partial_fourier` in (0.5, 1]: that share of the lines, the first ones left out;
* `acceleration`: every so many lines, counted from the centre, with `acs_lines` about the centre all the same.

`played_kspace` says which lines were sampled. In an echo-planar train both shorten the train, so that an earlier echo time is
possible and the distortion falls with the wider steps; those families do not take `acs_lines`, since steps of two sizes would distort in two ways:
write the calibration as a file without `acceleration`. A fast spin echo keeps its echo spacing and its effective echo time.

The multislice families take `bands`, the slices excited at a time (slice `g` with `g + slices / bands` and so on;
`sequence_multislice.slices_of_readout(slices, slice_order, readouts, bands)` names them), and `caipi_shift`, which steps kz from line to
line so that each slice moves by `1 / caipi_shift` of the reduced field of view from the one below it in its group. The receiver follows the lowest
slice, which stays in place. Play them with `play_volume(pulses=FullPulses())` through thin layers. The phases of the bands lower the peak of the
pulse; no pulse is stretched (VERSE) to lower it further, so check `b1_ut` of the report.

### Inversion-prepared, Dixon, diffusion and stimulated echoes

* `mprage`: `tr_ms` (from inversion to inversion), `ti_ms` (to the centre of k-space), `te_ms`, `echo_spacing_ms`, `flip_deg`,
  `partitions`, `dummies` (shots). One train runs through the partitions of one line, or through all lines of a 2-D file. `mp2rage` has two trains, so
  `ti_ms` and `flip_deg` hold two values, and its images `SET` 0 and 1 give the ratio that is free of density and receive field.
  `encode(text).tr_ms` of both is the echo spacing.
* `dixon`: `te_ms` holds two or three echo times; `readout="flyback"` reads all in one direction, `"bipolar"` in turn.
  `sequence_multi_echo.dixon_echo_times(field_t, echoes, earliest_ms=)` gives times at which fat at -3.4 ppm (an assumption) is against and along water.
* `diffusion_echo_planar`: a spin-echo planar file with a lobe on either side of the 180, `b_value` in s/mm^2 along `b_direction`.
  The b-value counts every gradient of the file, those of the slice and the image too, and is what `encode(text).b_value` returns; one below
  that of the image gradients alone is refused, while `b_value=0` plays no lobe. `lobe_ms` sets the length of the lobes; the files of a series
  with one `lobe_ms` and `te_ms` have the same timing. No twice-refocused or free waveform.
* `steam`: a stimulated echo with `te_ms`, `tm_ms`, `b_value` and `b_direction`. The timeline of a file follows the magnetisation that stays transverse,
  so read it with `encode(text, orders=sequence_diffusion.STEAM_ORDERS)`, whose `te_ms` runs from the first pulse and
  includes `tm_ms`. `sequence_pathway.pathway` gives k and b of any coherence pathway.

### Ultrashort and zero echo time

Both take `switch_us`, the time in which the coil rings down and the receiver wakes: nothing is sampled within it, and nothing is by default
lost to it (0). Both need a square matrix; grid them as below.

* `ultrashort_echo`: `te_us` from the end of a half pulse to the start of the readout gradient, which is sampled on its ramp from the
  centre on. Each spoke is played twice (`SET` 0 and 1) with opposite slice gradients, and the sum has the slice of the whole
  pulse; the pulse is slowed with the falling gradient (VERSE). `play` without `FullPulses` takes both halves as the ideal slice.
  Errors of the gradient, which spoil the sum on a scanner, come from the options of `play`.
* `zero_echo`: hard pulses of `pulse_us` under a readout gradient that turns a little between them. The samples within
  half the pulse and `switch_us` are missing: a hole at the centre of k-space, wide at a high bandwidth. At matrix 32 and a dwell of
  20 us the gridded image is off by 0.03 without a switching time, and by 0.54 with 20 us, which loses the centre and one step beside it.
  The hole is not filled here (no algebraic reconstruction, no PETRA or WASPI points).

### Fingerprinting

`fingerprinting` plays one excitation and one spiral interleaf per entry of `flip_deg`; `tr_ms`, `te_ms` and `phase_deg` are lists of
the same length or one value. `ti_ms` puts an inversion first, `balanced` leaves no net gradient, `shots` with `recovery_ms` repeats
the train with the interleaves moved on. The lists are the caller's: no schedule and no dictionary are supplied, but `play` on uniform maps
gives an entry. With a TR that varies `play` keeps more states than with a constant one, and a long train can pass its limit of 4096: raise
`min_amplitude`, or read the file with `ideal_spoiling`, which leaves out the refocused echoes that carry much of the T2 contrast.

### Labelled blood

Each file is one `condition`, `label` or `control`, of the same timing: the label, `delay_ms`, and one echo-planar image.

* `pseudo_continuous_labelling`: Hann pulses of `label_flip_deg` every `label_spacing_us` for `label_ms` under a gradient of `label_grad_mt_m`
  with the mean `mean_grad_mt_m`, at `label_offset_mm` from the slice. The control turns every other pulse by 180 degrees;
  `balanced=True` also makes its mean gradient 0, which needs a longer spacing at the default gradients.
* `vessel_encoded_labelling`: a gradient between the pulses labels the blood at `labelled_mm` and spares that at `control_mm` (x, y).
* `velocity_selective_labelling`: hard pulses of 90, 180, 180 and -90 degrees with four lobes along `velocity_axis`. A velocity `v` leaves
  `cos(pi v / cutoff_cm_s)` along z, and laminar flow above the cut-off is saturated.

In a stepped Bloch integration without relaxation, spins that cross the plane at 10 to 30 cm/s keep -1.00 to -0.92 of their magnetisation in the label
and 0.99 in the control; at 50 cm/s the label leaves -0.72. **The players do not carry blood from the label to the tissue**, so in `play` label and control
of tissue at rest are alike: perfusion signals come from `perfusion_kinetics.asl_series`. There is no background suppression, and a
label of 1.8 s is some 1800 pulses, too many for `FullPulses`, which its frequency offset needs: shorten `label_ms` to play it.

### The heart

The reader takes no trigger event, so the beat is a constant of the file: `rr_ms`, the first R wave at time 0, with every image
centred `trigger_delay_ms` after one. An irregular rhythm or a missed trigger is not written.

* `late_gadolinium`: every `beats` heartbeats an inversion and, `ti_ms` later, `segments` lines as spoiled gradient echoes. Choose the `ti_ms`
  that nulls healthy myocardium. `reference_flip_deg` reads a reference one beat later (`SET` 1) for a phase-sensitive image.
* `molli`: balanced single-shot images, one per beat after each inversion; `scheme` is 5(3)3 by default and `ti_ms` the first time after each
  inversion. `sequence_cardiac.molli_inversion_times` gives the time of every image. Fitted with three parameters and the Look-Locker correction,
  T1 comes out up to 12% low, as the readouts leave it. No motion correction and no fit are supplied.

### Radial and spiral

Both need a square matrix and field of view and reach `k = matrix / (2 fov)`; a disk of k-space is
covered. They are not Cartesian: grid the samples of `play` at `encode(text).k` with a NUFFT and
Pipe-Menon density compensation (`nufft2d_dcf_into`, `nufft2d_adjoint_into`; the trajectory is
`(ky, kx) * 2 pi fov / matrix`, fov in m).

* `radial`: diameters over pi, evenly or by the golden angle of 111.25 degrees (Winkelmann et al.,
  IEEE TMI 26:68, 2007). `spokes` defaults to `pi / 2 * nx`, rounded up. With `half_spokes` each
  readout runs from the centre over 2 pi (golden step 222.5 degrees), sampled from the start of the
  ramp; `te_ms` is then the time from the RF centre to the gradient's start, and `selective=False`
  drops the slice gradient and its rephaser. For half pulses and a receiver that needs time to wake
  see `ultrashort_echo`.
* `spiral`: Archimedean, neighbouring turns `1 / fov` apart, `interleaves` rotated evenly. The
  gradient is run as fast as the slew rate and amplitude limits allow from rest, by integrating the
  speed forward along the path (Lustig, Kim and Pauly, IEEE TMI 27:866, 2008), and ramps to 0 after
  `kmax`. Both limits bound the length of the gradient vector. The amplitude is also held to
  `1 / (fov dwell_us)`, so that samples along the arm are at most `1 / fov` apart: the default
  dwell of 20 us allows about 5 mT/m at 224 mm, so pass a short `dwell_us` (4 us allows 26 mT/m).
  The gradient raster is 10 us; `te_ms` is the time from the RF centre to the spiral's start.
  `edge_undersampling` lets the turns move apart evenly from the centre, `1 / fov` there, to that many
  times as far at `kmax`, for a shorter readout. Not written: spiral-in and concomitant-field compensation.

In a test with a smooth phantom at matrix 32 the gridded images differ from the object by an NRMSE of
0.035 (radial), 0.041 (golden angle), 0.061 (half spokes) and 0.008 (spiral), after one complex
scale. pypulseq and scanners have not read these files in our tests.

## Functional experiments

Repeated scans of an activating brain (BOLD): [functional-twin.md](functional-twin.md).
Magnetisation transfer and CEST scans: [saturation-twin.md](saturation-twin.md).

## Sources

The reader and writer were written from the Pulseq file format specification (CC BY 4.0). pypulseq
(MIT) is used only as a reference in one test; no code was copied from it.
