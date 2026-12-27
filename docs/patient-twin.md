# Patient twin (`spectramr_io.patient_twin`)

Seeded virtual patients as tissue maps of one slice. **Every patient is SIMULATED.** The maps
support no diagnostic claim and are not a model of any person or population.

```python
from spectramr_io import patient_twin as pt

spec = pt.PatientSpec("brain", "stroke", seed=3, stage="acute", hours=3.0, territory="MCA")
maps = pt.render_patient(spec, matrix=128, fov_mm=224, field_t=3.0, device="cpu")
pt.list_patients()   # the valid (anatomy, pathology, stage) triples
pt.tissue_table()    # every value with its status and reference
```

`maps` is a `spectramr_io.tissue_maps.TissueMaps`: `t1_ms`, `t2_ms`, `pd`, `adc` (mm^2/s),
`ppm`, `labels`, `lesion`, on `matrix * oversample` cells per axis, `(y, x)`. Cell `j` is centred
at `(j + 0.5) d/oversample - (N/2 + 0.5) d` for pixel size `d`. `record` holds everything drawn.
One spec gives identical bits on one device. A CUDA device samples in a CUDA kernel; folded
boundaries may differ from the CPU by the last bit of `sin`, `cos`, `atan2` and `pow`.

## Between-patient spread

Each patient multiplies T1, T2, PD and ADC of every tissue by `1 + cv z`, `z` standard normal and
clipped at two deviations. `cv` is 0.04 (an **assumption**). `PatientSpec(tissue_cv=...)` sets it,
one number for the four or `(t1, t2, pd, adc)`; the record then holds `tissue_cv`. Unset is 0.04,
bit for bit. The draws `z` do not depend on `cv`, so two spreads give the same patient scaled about
the table values. Chemical shift does not vary.

Refused: `cv` below 0 or at 0.5 and above (a value could reach zero), and a T1/T2 spread under which
the two extreme draws would put T2 above T1 in a tissue or lesion of the patient. The test uses the
extremes, not the seed's draws, so it does not depend on the seed. CSF limits a brain to about 0.18
when T1 and T2 have the same `cv`. Where the table's own values already have T2 above T1 (blood at
the lowest fields) no spread is refused for it.

## Anatomies

Analytic descriptions in mm, sampled at `slice_index` (-2 to 2), 5 mm apart for the brain and the
abdomen, 3 mm for the knee and the prostate, 8 mm for the heart. All shape and folding ranges are
assumptions.

* **brain** (0.006 to 11.7 T): axial, at the lateral ventricles. Scalp fat, skull, CSF, folded
  cortex, white matter, thalami, caudate, lentiform nuclei, ventricles, a superior cerebellum and
  brainstem behind the thalami (drawn on every slice, more superior than in a real head).
* **knee** (3.0 T): sagittal through one femoral condyle. Femur, tibia, one cartilage thickness
  per surface (1.4 to 2.2 mm), meniscal horns, joint fluid, fat, muscle. The patella carries no
  cartilage and no tendon or ligament is drawn. No knee ADC is sourced: `adc_known` is false
  unless `knee_adc` asks for the assumed values.

* **heart** (0.006 to 3 T): short axis. Both ventricles, papillary muscles, lungs, liver edge, aorta,
  spine, chest wall. No atria, valves or coronary vessels.
* **abdomen** (0.006 to 3 T): axial. Liver of two lobes with three vessels, spleen, kidneys with medulla
  and sinus fat, stomach and colon with gas on top, aorta, vena cava, spine. No pancreas, gallbladder,
  ribs or small bowel.
* **prostate** (0.006 to 3 T): axial pelvis. Peripheral and transition zone, bladder, rectum with gas,
  femoral heads, pubic bones, sacrum. No seminal vesicles, urethra or capsule.

Outside the brain T1 is the 3 T value times `(B0 / 3 T)^n` and T2 is held: `n` is 0.275 for liver and
renal cortex (the ratio of 3 T to 1.5 T in [48]; borrowed for spleen and medulla), 0.423 for blood [19],
and that of muscle, an assumption, for the rest.

## Pathologies

| Pathology | Anatomy | Features | `severity` sets |
|---|---|---|---|
| `multiple_sclerosis` | brain | 3 to 20 ovoid lesions, 3 to 15 mm, periventricular (perpendicular to the ventricle), juxtacortical, infratentorial [33]; lesion 0 is on slice 0 | count and size |
| `stroke` | brain | one of ACA, MCA, PCA, vertebrobasilar, one side; acute (0 to 9 h), subacute, chronic | size |
| `tumour` | brain | necrotic core, enhancing rim, oedema in white and deep grey matter; radial mass effect; `contrast_agent` shortens the rim T1 | diameter, 15 to 50 mm |
| `cartilage_damage` | knee | 1 to 3 focal defects filled with fluid, degenerated cartilage around and below | depth (fraction of thickness) and width (4 to 20 mm) |
| `infarct` [50] | heart | a wedge of the LAD, LCx or RCA territory from the cavity outwards; acute with oedema around it, or a chronic scar. The wall keeps moving and a scar does not thin it unless the spec has a `HeartFunction` ("The work of the heart") | width and transmurality, 50 to 100 percent |
| `liver_lesion` | abdomen | one ball in the right lobe | diameter, 12 to 44 mm |
| `fatty_liver` | abdomen | fat in the whole liver, with the T1, T2 and chemical shift of fat; a `Slab` of water and fat, which `scan` adds. No volume | fat fraction, 5 to 35 percent |
| `cancer` [49] | prostate | one ball in the peripheral zone: low T1, T2 and ADC | diameter, 8 to 20 mm |

`severity` acts on every pathology of the table and is refused for `healthy`; `hours` (acute stroke,
0 to 9) and `territory` act on stroke only. `hours` without `stage` is refused when the seed draws
another stage than acute, so give `stage="acute"` with it. A slice that misses the lesion has an
empty mask.

Refused by name: an unknown anatomy, pathology, stage or territory; a pathology on the wrong
anatomy; `stage`, `hours` or `territory` without stroke; `contrast_agent` without tumour; a field
strength with no cited values; a pixel above 0.7 mm for `cartilage_damage` or above 2 mm for
`multiple_sclerosis`, 3.2 mm for `cancer` or 3.6 mm for `infarct`.

## Several diseases in one patient

```python
spec = pt.PatientSpec(
    "brain", "tumour", seed=3,
    also=(pt.Disease("stroke", stage="acute", hours=2.0), pt.Disease("multiple_sclerosis")),
)
maps = pt.render_patient(spec, matrix=128, fov_mm=224, field_t=3.0)
pt.disease_masks(maps)   # {"multiple_sclerosis": mask, "stroke": mask, "tumour": mask}
```

The options of the spec (`severity`, `stage`, `hours`, `territory`, `contrast_agent`) are those of
`pathology`; each `Disease` in `also` has its own. Possible combinations: any of
`multiple_sclerosis`, `stroke` and `tumour` in a brain, and `liver_lesion` with `fatty_liver`.
Refused by name: a disease given twice, `healthy` with another disease, and a disease of another
anatomy. A pixel must be fine enough for every disease.

**Overlap (assumption).** A cell holds one lesion, so where two overlap the one painted later wins:
`fatty_liver` first, then `multiple_sclerosis`, `stroke`, `tumour`, `liver_lesion`. So a focal liver
lesion holds no fat, a stroke replaces MS lesions and a tumour, oedema included, replaces both. A
disease can therefore be partly or wholly hidden. No interaction of the diseases is modelled. The
tumour's mass effect moves the anatomy, not the other lesions, which show only where their host
tissue is afterwards.

`maps.lesion` is the union. The labels differ between diseases, and `disease_masks(maps)` gives one
mask per disease, empty where the slice misses it. The record has `pathology` joined with `+` in the
painted order, `diseases` (one record per disease, with what a single-disease record holds),
`overlap_rule`, and `contrast_agent` if a tumour has it.

The first disease (`pathology`) draws exactly what it draws alone. Each further one has its own draws,
which do not depend on the other diseases or their order, and differ from those of a patient who has
it alone. One disease gives the maps and record of before, bit for bit.

What the rest of the library does with such maps:

* `render_volume`: every disease is a body in 3-D, as alone. A combination with `fatty_liver` has no
  volume.
* `insert_lesion`: adds its lesion on top.
* `course` and `tumour_growth.with_tumour`: **refused**, since they rewrite the one lesion of the
  maps and would lose the others. Growth densities (`grow_tumour`) can be computed but not applied.

## Breathing and the heartbeat (`patient_motion`)

`render_patient(..., phase=(breath, beat))` deforms a heart, an abdomen or a prostate; the drawn tissue
values and lesion stay with it. The liver moves 6 to 15 mm to the feet; kidneys follow 0.75 of that,
stomach and spleen 0.85, the heart 0.6, and the belly wall rises. At end-systole the cavity radius is
0.64 of its diastolic one and the section of the wall 1.136 times as large, so the wall thickens.

`play_moving(seq, render, scanner, physiology, noise_seed=..., matrix=...)` plays the sequence through
each phase and takes the samples of every excitation from the phase at its time. **Approximation**: each
phase is played as if the patient had always been in it. For a rigid shift under a spoiled gradient
echo this agrees with the exact `Motion` of `scanner_errors` (tests/test_patient_motion.py). A breath
hold is `breathing=None`; `gate_ms` puts `shots_per_beat` excitations after each R wave, without
playing the wait in a regular rhythm. A moving wall does not make its spins flow (next section). `cine`, below, gates by measured beats or
not at all; navigator gating is not in it.

`scan_moving_volume(seq, render, scanner, physiology, noise_seed=..., matrix=..., slab_mm=...)` does the
same for a volume, with `render(phase)` returning its layers. `image` is `scan_volume` (default) or
`play_volume`; only the lines of a phase are computed, and `condition(phase)` may give each phase its own
scanner.

### Irregular beats, and a gate that errs (`heart_rhythm`, `rhythm_draws`)

`patient_motion.heart_state(times_s, heartbeat, tr_s)` is the one map from the time of an excitation to the
state of the heart: `cycle` (beats plus the share of a *regular* beat, so that `cycle % 1` is 0.35 at every
end-systole), `contraction` (what the renderer draws), `beat` and `stroke`. `Heartbeat(900.0)` beats
regularly, as before to the bit. `Heartbeat(900.0, beats_ms=(...), before=n)` has the RR intervals listed;
the first `n` of them precede the scan, and before the list every beat was regular.

* **Systole** ends 0.35 of the regular interval after the R wave, whatever that interval is: `rr_ms` is the
  patient's RESTING rate, and patients of other rates scale. Around it single beats follow a slope: 1.7 ms shorter for each
  beat/min that the rate of the interval before is higher (1.6 in men, 1.8 in women, one fit over all beats of
  volunteers at rest in real-time MRI [Meyer 2017]). A change of the interval from 600 to 1200 ms lengthens systole
  by 85 ms; diastole takes the other 515. That one person's beats follow the slope of the pooled fit is an assumption.
* **Filling** (`heart_filling`, in `record["filling"]` of a cine) has two parts: early, right after systole, and by the atrium, in the last 0.14 of the regular interval
  before the next R wave. Their peak rates are the means of 120 healthy adults [Maceira 2006]: 3.6 and 2.5 end-diastolic
  volumes per second over all ages, 4.8 and 1.5 at 20 to 29 years, 2.3 and 3.5 at 70 to 79.
  `Heartbeat(filling=Filling.published(age, sex))` takes those of one age, `Filling.of_rates` any others. The atrium then fills 0.30 of the area that a beat
  ejects (0.18 to 0.43 with age). Assumptions: the share 0.14, a cosine for each part, that the rates hold at 65 beats a minute, and that both parts
  scale with the regular interval. The volumes at end-diastole and end-systole, and so the ejection
  fraction, do not depend on it. A beat that comes earlier starts from a ventricle that is not full.
  In atrial fibrillation no atrium contracts, nor before an ectopic beat (`kicks`): the ventricle
  stays at what the early filling gave it.
* **Stroke volume** over that of a regular beat is `1 + 0.33 ln(RR1/RR) - 0.15 ln(RR2/RR)`, `RR1` the
  interval before the beat and `RR2` the one before that. In atrial fibrillation with normal ventricles these are the slopes of
  the peak ejection velocity, over that velocity at an interval of 1 s [Ko 2005]. That volume follows velocity, that the same
  share holds around another resting interval, that the logarithm is natural (not stated) and that the two add
  are assumptions. `strengths` multiplies it beat by beat.

`stroke` is a ratio of AREAS of one slice, through the middle of the ventricle: the area its cavity loses from
the start of the beat to end-systole over what a regular beat takes from it. It is not a ratio of volumes: the
ventricle also shortens, so a beat of area ratio 0.8 or 1.2 has a volume ratio of 0.82 or 1.18. It equals
the change in the drawn slice of a healthy heart, before the phases are rounded to `levels`. Speeds of blood
in a beat scale with it. A beat may contract up to 1.5 times as much as a regular one (area ratio 1.34); a
list of beats that asks for more is refused. The rhythms below, with their defaults, stay
under it: none of 800 drawn scans each (10 min, mean RR 550 to 1300 ms) went beyond 1.11 (variable),
1.18 (fibrillation) and 1.48 (the beat after an ectopic pause).

`rhythm_draws.draw_beats(heartbeat, rhythm, seed, duration_s)` draws the list:

| `rhythm` | What varies | Values |
|---|---|---|
| `variable` | successive intervals of a stationary normal process | SDNN 50 ms, RMSSD 42 ms, norms of healthy adults at rest (mean RR 926 ms) [Nunan 2010] |
| `ectopic` | besides, a beat comes early at the rate `rate`; the pause after it makes up for it | the early beat ejects `stroke` 0.44 of a regular one, its short filling included (one patient with frequent early beats, 23.5 of 52.9 ml); the beat after the pause ejects 0.84 to 1.32 of it, `after_low` to `after_high`, the range between patients [Contijoch 2016]. Assumptions: any value of that range alike, beat by beat; rate 0.15; interval `coupling` 0.6 of the regular one, 0.58 or more; a full pause |
| `atrial_fibrillation` | every interval by itself, 0.69 to 1.47 of the mean, coefficient of variation 0.20 | the range is that of 16 patients, all on propranolol, whose coefficient was 0.24, and 0.20 after methylatropine [van den Berg 1994]; independence is an assumption |

With `gate_ms` each group of `shots_per_beat` follows the first detected R wave that comes when the scanner
is free again, so a short beat can be passed over. `real_times` gives the clock: the waits count for the
rhythm and the breathing. (A regular gated heart keeps its old clock, which leaves out the waits.)
`triggers_s` lists the waves the scanner sees, none before the start of the scan at 0 (refused); `draw_triggers(heartbeat, seed, duration_s, missed=, false=)`
drops some and takes an end-systole, where the T wave ends, for others. At 7 T a vectorcardiogram missed 113
and added 76 of 4634 waves [Hamilton-Craig 2021]. `heart_state(...).beat` and `.cycle` say what each readout really saw.

Real blood leaves the slice between the pulses of a spin echo and is dark there. `blood_outflow(maps,
span_ms)` scales its proton density by `1 - v span / thickness`, with `span_ms` from the excitation to the
last refocusing pulse and one plug velocity per patient of 10 to 30 cm/s (an assumption). Without that
call blood is as bright as its long T2 makes it.

### The work of the heart (`heart_function`)

```python
from spectramr_io.heart_function import HeartFunction, ventricle_truth

work = HeartFunction(ejection_fraction=(0.35, 0.6), wall_motion="akinetic")
spec = pt.PatientSpec("heart", "infarct", seed=3, stage="chronic", severity=0.8, heart=work)
rest, squeezed = pt.render_phases(spec, [(0, 0), (0, 1)], matrix=128, fov_mm=360, field_t=1.5)
truth = ventricle_truth(squeezed)   # cavity, wall, thickening, circumferential, area_mm2, volume_ml, ejection_fraction
```

Without `heart` every render is identical to the bit to what it was. With it:

* `ejection_fraction` (a number or a range the seed draws from) is that of the VOLUME of the left ventricle at a
  contraction of 1. Left out, the ventricle contracts as it always did, an ejection fraction of 0.639 (published
  for healthy adults: 0.64 +- 0.08 in men, 0.66 +- 0.07 in women [Kawel-Boehm 2020]). `cavity` and `wall` scale the
  radius of the cavity and the thickness of the wall at rest: a wide cavity with a low fraction is a dilated heart.
  Which values go with which disease is the user's to say; none is claimed here. At a fraction of 0.75 and more the
  cavity left at end-systole is small (24 ml, and a radius of 12 mm in the middle slice, against 34 ml and
  14 mm at 0.639; seed 3); from 0.82 the healthy ventricle cannot reach it and it is refused.
* `wall_motion` is how the wall of an infarct thickens, as a share of healthy muscle: `normal` 1, `hypokinetic`
  0.5, `akinetic` 0, `dyskinetic` -0.25 (it bulges and thins), a number
  from -0.5 to 1, or `graded`: the share falls with the depth of the infarct
  through the wall, to 0 for a transmural one. The names are the usual ones; the numbers are assumptions. Measured
  thickening was 4.0 +- 2.6 mm where less than half the wall had enhanced, 1.0 +- 1.0 mm where more had, and 4.3 +- 1.7 mm
  in healthy segments [Muehling 2007], so `graded` is of the right order at both ends and too low in the middle. Over
  `border_deg` (25, assumption) beside the infarct the motion goes smoothly over to that of healthy muscle, and over the same
  length of wall above and below it. The share holds at every height of the infarct. The moving region is the drawn lesion: of
  a chronic infarct the scar, of an acute one the oedema too, whose muscle is stunned. The smallest lesion is
  not small: at severity 0.01 a scar is 44 degrees wide and 29 mm high, and set to `akinetic` it lowers the
  ejection fraction from 0.639 to 0.55 (0.42 at severity 1; seed 3). Two infarcts in one heart are refused.
  With a given `ejection_fraction` the healthy wall works harder to reach it; what it cannot reach is refused.
* `scar_thickness` (0.6, assumption) is the wall left by a chronic infarct, of its thickness at rest.

| Value | Where from |
|---|---|
| ejection fraction in health 0.639 | the model's own; published 0.64 +- 0.08 (men) and 0.66 +- 0.07 (women) [Kawel-Boehm 2020] |
| thickening falls with the depth of the infarct | published [Muehling 2007] in two classes of depth; the straight line `graded` draws through them is assumed |
| 1, 0.5, 0, -0.25 for `normal`, `hypokinetic`, `akinetic`, `dyskinetic` | the names are clinical usage; the numbers are assumed |
| `scar_thickness` 0.6, `border_deg` 25 | assumed: no measured value was found |
| ejection fraction, cavity and wall of a dilated or thick heart | not set by the library: the user gives them |

**What is ejected.** `heart_function.stroke_share(maps)`, also in the truth, is the volume a regular beat ejects over that
of the same heart in health: 0.5 at half the ejection fraction, 1 when a ventricle 1.26 times as wide makes up for it. The speed that
`blood_outflow` draws scales with it, and a speed the caller gives stays as given. The velocity of `BloodFlow`
and of a `VelocityField` is the caller's: multiply it by `stroke_share`, and by `HeartState.stroke` for one beat. That mean speed goes
with the ejected volume, at a fixed area of the vessel and a fixed time of ejection, is an assumption.

**What is conserved.** The ventricle is an ellipsoid whose radii depend on the angle. With the option it also
shortens, so that a healthy wall keeps its volume exactly at every contraction (without it the drawn volume grows by 2.2 percent at
end-systole). With an infarct, or its thin scar, the parts of the ventricle
move differently and the wall is not kept exactly: at severity 0.8 it loses 1 to 3.4 percent at end-systole, most when the
region is dyskinetic (3.7 at severity 1). Blood fills what the wall leaves:
its volume changes with the beat, as it does through the valves, which are not drawn. Nothing else of the body gives way.

**Both ventricles eject the same volume**, at every contraction, so in every beat of any rhythm: without a shunt or a leaking
valve, which the library does not have, they must. In health the right one's ejection fraction is 0.585 (0.485 to 0.685, by its drawn size): published
0.57 +- 0.08 in men and 0.60 +- 0.07 in women, papillary muscle counted as volume [Kawel-Boehm 2020, table 10]. Its volume
at end-diastole follows from that and the stroke volume; a heart that ejects more than 0.74 of it, the upper reference limit in women, gets a wider one, and one that ejects less than in health
keeps its size. It shortens along its axis as much as the left one, an assumption. The image of the right ventricle, and the myocardium around it, therefore
differ from those of a heart without the option, whose right ventricle ejects 0.36 of its volume on average: use `HeartFunction` where the function of the heart matters.

**The truth** is computed from the same closed form as the image: masks of the cavity (papillary muscles included, as in clinical
volumes) and of the wall, and per cell of the wall the change of its thickness and the circumferential strain, both
against the same angle at rest. They are engineering strains, `length / length at rest - 1`. The circumferential one is that of
the line of tissue around the ventricle, `sqrt(r^2 + (dr/dtheta)^2)` over the same at rest: on the border of a region that does not
move that line runs inwards too, and is stretched where the radius alone would call it shortened. `area_mm2` is of the slice,
`volume_ml` of the whole ventricle in this phase, `ejection_fraction` of a regular beat. `record["heart"]["right"]` has the
right ventricle's `end_diastolic_ml`, `end_systolic_ml`, `ejection_fraction` and `volume_ml`, without masks.

`lesion_carry` follows the same motion, so a lesion drawn at rest moves with an infarcted wall.

### Cine: real time, gated, and gated wrongly (`cine`)

```python
from spectramr_io.cine import acquire_cine

render = lambda phases: pt.render_phases(spec, phases, matrix=128, fov_mm=360, field_t=1.5, device="cuda")
heart = draw_beats(Heartbeat(850.0), "atrial_fibrillation", seed=1, duration_s=30.0)
got = acquire_cine(seq, render, scanner, Physiology(Breathing(4.5), heart), frames=200, matrix=(128, 128),
                   noise_seed=4, mode="real_time", acceleration=8)
got.kspace, got.sampling, got.time_s, got.beat, got.true_kspace(), got.maps[got.truth[7]]
```

`seq` is the sequence of ONE frame that reads each line after its own excitation (`balanced_ssfp`,
`gradient_echo`). `mode`:

* `real_time`: frame after frame without a gate. With `acceleration` R a frame reads every R-th line and
  the next frame the lines beside them.
* `prospective`: after each R wave the scanner sees and `gate_ms`, `views` lines of every frame in turn, the next
  `views` in the next beat.
* `retrospective`: `views` lines over and over until the next wave the scanner sees; afterwards each frame takes, for each line, the readout nearest in
  `measured_phase`, the share of the interval between the two detected waves. A real beat of another length is
  so stretched to one, and a missed wave makes one interval of two beats: the errors of a real reconstruction.

`time_s`, `beat`, `cycle`, `contraction` and `breath`, `(frame, line)`, say what each line really saw, whatever the scanner
believed. The truth of a frame is the state in the middle of its readouts (`real_time`) or, breath out, of its share of a regular
beat (gated); `ventricle_truth(got.maps[got.truth[f]])` gives its areas and strains when the patient has a
`HeartFunction`.

**The steady state.** Every line has the magnetisation of a sequence that has run for long: the exact fixed point of one repetition
for each tissue, off-resonance, B1 and place in the slice profile, not the end of many dummies
(`scanner_running.play_running`). The dummies of `seq` then do not matter. Against a Bloch recursion of our own the image differs by 0.002
(balanced), 0.004 (RF-spoiled) and less than 0.0001 (ideally spoiled). After 20 dummies a balanced sequence of TR 3.4 ms is still 0.33 off.
With `start_up=True` a real-time cine begins right after the dummies of `seq`, as a real scan does; `record["settling_lines"]`
says how many lines are not steady yet. Diffusion between the pulses is left out, and refused where it would take more than 1 percent.
Concomitant fields and nonlinear gradients are in it too (`running_errors`), and eddy currents if the sequence is RF-spoiled, as a phase
of every cell per line and per sample, from the gradients each line really plays. Each line is taken as repeated for ever, but a real line
remembers the one before, which is another one after every jump of the line order. Against a scan played pulse by pulse in the
order of the cine, relative error of k-space (one heart):

| Sequence and error | lines, TR | in order | every 4th line | retrospective, 8 a beat |
|---|---|---|---|---|
| balanced, concomitant (B0 along the bore) or nonlinear fields | 48, 3.4 ms | 0.0014 | 0.0014 | 0.0014 |
| balanced, concomitant fields, B0 across, 0.55 T or more | 48, 3.4 ms | 0.0016 | 0.0020 | 0.0028 |
| the same | 96, 5 ms | 0.0025 | 0.0035 | 0.0061 |
| the same at 0.3 T (refused) | 96, 5 ms | 0.006 | 0.013 | 0.024 |
| the same at 0.1 T (refused) | 96, 5 ms | 0.017 | 0.037 | 0.060 |
| the same at 64 mT (refused) | 96, 5 ms | 0.024 | 0.053 | 0.086 |
| RF-spoiled, any of the three; eddy currents of 0.3 to 100 ms | 48, 8 ms | 0.006 | 0.006 | 0.006 |
| the same | 96, 8 ms | 0.007 | 0.018 | 0.011 |

It grows with the number of lines and with a shorter TR; more than 96 lines were not measured. It is the same in every repetition of a
scan, so averaging does not remove it, and noise-free targets hold it. `record["order_error"]` holds the measured value where the cine lies
within these cases and None beyond, and `record["order_case"]` says which. Of the RF-spoiled rows, 0.003 is there without any of these errors.

Two cases are refused by name by the usual method, because a jump disturbs the magnetisation of the pulses that follow: a balanced sequence below 0.5 T with
concomitant fields and B0 across the bore, and eddy currents of a balanced sequence (0.19 off where the effect itself is 0.08 to 0.14).
**`acquire_cine(..., method="stepped")`** has both: it plays the pulses of a balanced sequence in the order of the scan, one rotation of
every cell each (`running_order`), waits of a gate and lines that no frame takes included. The first lines, as many as an image has, were
played over and over before the scan. Each state of the patient is still taken as having always been there.
What that leaves out was measured with the usual method, next paragraph, and the stepped method takes the states alike.
`still` is a scan of whole frames, line after line. Errors of k-space against scans played pulse by pulse, whose own steps are 0.0009
to 0.0016 of them, at 48 to 192 lines and all orders of the table: concomitant fields at 64 mT with B0 across 0.0009 to 0.0024;
eddy currents of 0.3 to 100 ms 0.0006 to 0.0026; both together, 64 mT to 1.5 T, 0.0008 to 0.0019, on and off the isocentre. The concomitant
field is that of the gradients with their eddy currents, in both methods; without them it
would be 0.036 off at 64 mT for an eddy current of 0.005 and 3 ms. RF-spoiled sequences are refused there; the usual method has them.

`offset_mm` is the place of the slice along z from the isocentre, as in `scanner_twin.play`, and is in the record. With concomitant fields at
64 mT, k-space of a slice at 50 mm is 0.03 to 0.13 off that at the isocentre, at 1.5 T 0.002. With B0 along the bore the lines of a slice
off the isocentre remember those before too, so below 0.5 T a balanced one further than 20 mm away needs `stepped`: `steady` would
be up to 0.032 off at 50 mm and 0.068 at 80 mm (64 mT, 96 lines).

| 200 real-time frames of every 4th line, 36 states, 8 coils, V100 | 96 x 96 | 128 x 128 | 192 x 192 |
|---|---|---|---|
| `steady`, no errors | 0.07 s, 0.4 GiB | 0.09 s, 0.7 GiB | 0.18 s, 1.7 GiB |
| `stepped`, concomitant fields | 2.0 s, 0.8 GiB | 3.0 s, 1.1 GiB | 6.7 s, 2.4 GiB |
| `stepped`, concomitant fields and two eddy currents | 3.7 s, 0.9 GiB | 5.9 s, 1.4 GiB | 17 s, 2.9 GiB |

`start_up` refuses all three errors, and a cine the
scanner's own `Motion`.

**What a line does not remember.** Each line is that of a patient who has always been in its state: the magnetisation does not know
that the wall, or the slice of tissue, was elsewhere a moment ago. Against particles that keep their magnetisation
(one phantom, slice 8 mm, a breath of 4.5 s, RR 850 ms), mean error of a frame, and the largest:

| Motion | balanced, TR 3.4 ms | spoiled gradient echo, TR 8 ms |
|---|---|---|
| beat alone | 1.5 % (2.3 %) | 0.2 % (0.3 %) |
| and 4 mm of breathing through the slice | 5.6 % (9.5 %) | 4.9 % (8.4 %) |
| and 8 mm | 12.5 % (19.6 %) | 11.3 % (17.8 %) |

`record["through_slice_mm"]` is the largest way of the heart through the slice in the scan, and `record["history_error"]` the mean error
the table gives for it (`cine.history_error`): an estimate, not a bound. In a breath-hold it is that of the beat alone.

**Fresh blood (`inflow=True`).** Blood that enters the slice has not seen its pulses and is brighter. By default all blood is as at rest.
With `inflow=True` and a patient with a `HeartFunction`, the volume of each ventricle moves its blood (`chamber_flow`): the apex is closed, so a layer
of blood keeps the volume below it, going down as the ventricle fills and up as it empties; what the ventricle has no room for has
left it, and blood at equilibrium takes its place. Parcels of equal volume, 512 in the slice, are followed pulse by pulse, all three
components of their magnetisation and the slice profile included (`balanced_history`, `kernels/parcels.rs`). A regular beat that is a whole number of
repetitions, in a breath-hold, is one lap that repeats for ever; else every pulse is played from six T1 before the scan, at the times the scan has them
(`cine_pulses`): a balanced sequence turns the blood from pulse to pulse, so a beat rounded to whole pulses is up to 0.02 of k-space off. Between the groups of a gated scan the pulses go on; the last wait before a group is one to two repetitions. The signal of the parcels over that of blood at
rest multiplies the blood in every line, at its own pulse, and in the true frames (`cine_inflow`), with both methods. No speed is given: it
follows from the ejection fraction, the rhythm and the filling.

```python
got = acquire_cine(..., inflow=True)
got.record["inflow_gain"]  # of every frame: signal of the blood of the left ventricle over that at rest
```

Balanced, flip 50 degrees, TR 6 ms, 1.5 T, 8 mm: 1.17 to 1.77 over the frames, k-space 0.16 off that without inflow. A spoiled gradient echo of 20 degrees: 1.4
to 9.9, 0.37. `states`, `maps` and `still` then have one row for every state and pulse that a frame shows. Checked against closed
forms of one speed (1e-4, balanced and spoiled) and a plain recursion of its own in double precision (2e-4); 512 parcels, the
rounding of off-resonance and flip angle, and the few modes that carry the gain are about 0.004 off a much finer cine.

Cost on a V100 for 200 frames, 36 states and 8 coils, without and with it: at 128, steady 0.20 and 0.75 s, stepped 2.8 and 3.2 s; at 192, 0.21 and 0.78 s, 5.9 and
6.7 s. With maps of B0 and B1 the steady one takes 0.9 s at 128 and 2.1 s at 192, with breathing 1.4 and 2.4 s, most of it to play the blood once for each of about 35 modes of its gain;
memory at 192 is 1.6 to 3.9 GiB instead of 1.2 to 1.4. At 192 the beat was not a whole number of repetitions, so every pulse was played.

What it leaves out: the speed is the same over each section (`inflow_profile="plug"`, the only one yet). With a parabolic
profile of the same flow through a round section, blood of one steady speed of 2 to 20 cm/s would be 3 to 5 % darker in the balanced sequence above and 4 to 10 % in
the spoiled one. Nor is there the jet through the valve, vortices and mixing. The blood of the ventricles alone moves; that of the aorta in the
slice, and of any other vessel, is at rest. It is excited in the slice alone, takes the field and flip angle of the place it is
seen in, and gets no phase from its velocity. The blood of a sequence that is not balanced is ideally spoiled, whatever the file plays: against particles with a phase cycle
of 117 degrees and the spoiler of the file (TR 8 ms, one patient, one spoiler) its gain is 7 % off (rms) at a flip angle of 12 degrees and 17 % at 20 degrees. With eddy
currents the blood takes the mean repetition, not each. Refused by name: `start_up`, a heart that does not beat, a patient without `HeartFunction`, and a balanced sequence with a
spread of the field within a voxel.

**Noise** is drawn per readout. Two frames of a retrospective cine that take the same readout have the same noise in that line.
`cine_order.retrospective_plan(lines, frames, tr_s, views, heartbeat)` gives the frame, line, time and readout of every sample line.

Every distinct state of the scan, rounded to `Physiology.levels`, is rendered and computed once, `batch` of them together, and the
lines are gathered from those: a longer scan costs little more. On a P100 with 8 coils and 6 levels:

| Frames | 128 x 128 | 192 x 192 |
|---|---|---|
| 50 | 0.09 s, 1.9 ms | 0.23 s, 4.6 ms |
| 200 | 0.10 s, 0.5 ms | 0.26 s, 1.3 ms |
| 200, starting up | 1.62 s, 8.1 ms | 3.23 s, 16 ms |
| 1000 | 0.16 s, 0.16 ms | 0.35 s, 0.35 ms |

(time of the whole cine, and per frame; at most 2.5 and 6.0 GiB). One still scan of 128 x 128 played pulse by pulse takes 0.62 s. Flowing blood, radial and
spiral readouts and echo trains are refused or not in it. So are `gate_ms` in a cine that is not prospective, and `shots_per_beat`,
whose place `views` takes.

## Flowing blood (`blood_flow`)

`replace(maps, flow=BloodFlow(...))` makes the blood move, in `scan`, `play` and `play_moving`; without it
nothing changes. One velocity holds for all blood: `systolic_cm_s` 40 and `diastolic_cm_s` 10 (both
**assumptions**), systole being the first 0.35 of a beat of `heartbeat` (also an assumption), along
`direction` (default through the slice), with `profile` `laminar` (velocities spread evenly from 0 to
twice the mean, as in a round vessel) or `plug`.

* **Inflow**: the slice holds the share `r = v TR / d` of spins that saw 0, 1, ... earlier pulses, each
  from the Bloch recursion from equilibrium (spoiled, or balanced on resonance). Gradient echo, balanced
  and segmented echo planar; a sequence with refocusing pulses gets none.
* **Velocity phase**: `-2 pi v . int g_eff(t) t dt`, the integral taken over the played gradients from the
  excitation to each sample, negated at refocusing pulses. It grows along a readout, which displaces the
  blood by `v_x TE` along the readout from its place at the excitation. A laminar spread then
  loses the share `1 - |sinc|`.

The blood is run a second time on its own, so a scan with flow costs about one more play of the blood
cells. Not modelled: the history that earlier repetitions leave in moving
transverse magnetisation (so balanced and fast spin echo are approximations), a preparation pulse before a
gradient echo (refused), vessels in plane beyond one direction (see the velocity per cell below),
turbulence. A 3-D acquisition takes the flow of a slab instead (below).
Checked: inflow against 4000 spins followed one by one (2e-3 relative), the moment of a pair of gradient
lobes against area times distance (1e-6), the laminar loss against its closed form (2e-3).

### A velocity per cell (`velocity_field`, `vessel_flow`)

`replace(maps, flow=VelocityField(v))` gives each cell its own velocity, `v` float32 `(3, h, w)` or
`(T, 3, h, w)` in cm/s along x, y, z, `T` frames over a beat. `play` serves it; `scan` and the volume
players refuse it (a slab has its own flow, below). A cell carries `exp(-2 pi i v . M1)` with the first
moment of the played gradients about the excitation at each sample. `M1` differs between readouts (phase
encoding) and, for blood that moves along the readout, between samples, so the moving cells are played at
a few moments and combined by interpolation (phase factor within 1e-6). This costs a few extra plays;
more than 1024 are refused.

The velocity of a cell is that at its place **at the excitation**. The image shows the blood displaced: by
`v_x TE` along the readout and by the velocity times the time of the lobe, about 1 ms, along the phase
encoding. The middle cerebral arteries of `add_cerebral_vessels`, the only vessels of the table that move
along x in a slice, are displaced by 2.8 mm at a TE of 3.5 ms and 4 mm at 5 ms (80 cm/s). They are drawn
as discs of 5 mm, so most of that blood is imaged beside its disc, and nothing takes its place: a voxel of
the disc does not decode to its true velocity. `add_cerebral_vessels(maps, footprint="path")` draws them
along x instead (below), and `vessel_volume` as tubes in a slab.

Blood that is out of the field of view along the readout when it is read gives no signal, as behind the
receiver filter of a scanner; along a phase encoding it folds to the other side. No blood enters from
outside the maps, so a vessel that comes in along the readout is dark over its first `v_x TE`: keep such
an inlet out of a comparison, or take a larger field of view. The edge is that of readouts with a constant
gradient; ramp-sampled and spiral readouts have none, nor a `BloodFlow` with radial readouts.

`vessel_flow.vessel_velocity(maps, frames=16, profile="laminar")` fills the vessels and chambers of a
`heart` or `abdomen`. A brain has none: `add_cerebral_vessels(maps)` paints four (two middle cerebral
arteries, an anterior cerebral artery, the superior sagittal sinus) with the blood values of the heart;
without that call a brain is unchanged. Every number here is an **assumption**:

`add_cerebral_vessels(maps, footprint="path")` draws the two middle cerebral arteries where their paths of
`vessel_volume.add_cerebral_paths` lie in the middle of the slice: a band 5 mm wide along x, about 30 mm
long, from the bend by which they rise into the slice to their end. The vessels through the slice stay
discs, and `record["cerebral_vessels_footprint"]` names the choice; the default `"disc"` is unchanged. A
cell has the velocity at its centre, with the speed of the table on the axis. Its inflow follows the way
its blood has come in the slice (`VelocityField.along`), as in a slab: bright at the bend, near the steady
state at the end. A balanced sequence needs `inflow=False` then. Phase contrast of one patient at 2.3 mm,
venc 150 cm/s, end of the systolic rise, without noise; x velocity against the truth, cm/s rms:

| Voxels full of lumen | disc, TE 3.5 / 5 ms | path, TE 3.5 / 5 ms |
| --- | --- | --- |
| all vessels | 16 / 40 | 9 / 11 |
| the two arteries | 40 / 98 (2 voxels) | 11 / 13 (26 voxels) |
| the arteries beyond the first 3 columns | | 6.5 / 6.5 |

The 6.5 is the mixing of a vessel two voxels wide with the tissue beside it; it is the same with the
displacement switched off. The displacement shows at the ends: in the first 3 columns (7 mm) the decoded
speed is 24, 20 and 13 cm/s low at 3.5 ms and 28, 26 and 18 at 5 ms, as no blood follows from below the
slice, and past the end about 2 voxels (4 mm) of tissue read 60 to 140 cm/s where the truth is 0.

| Vessel | Peak systole / diastole, cm/s | Direction (x, y, z) |
| --- | --- | --- |
| `aorta` | 100 / 15 | -z |
| `vena_cava` | 30 / 20 | +z |
| `liver_vein` | 20 / 18 | +z |
| `left_ventricle` | 80 / 50 | +z in systole, back in diastole |
| `right_ventricle` | 60 / 40 | as the left |
| `middle_cerebral_left`, `_right` | 80 / 35 | +x, -x |
| `anterior_cerebral` | 60 / 25 | +z |
| `sagittal_sinus` | 20 / 15 | -z |

Systole is the first 0.35 of a beat; an artery or vein rises from its diastolic speed by a half sine, a
chamber follows a half sine out and another back. `laminar` is `1 - (r/R)^2`, `r/R` from the distance
to the wall of the connected region of blood; `plug` is flat. `Jet(vessel, narrowing, peak_cm_s)` is a
stenosis: flow in the core of radius `(1 - narrowing) R`, rest around it, peak by default the vessel's
over `(1 - narrowing)^2`. The lumen itself is not narrowed. Not modelled: wall motion, transport of
spins between cells from one excitation to the next, acceleration, turbulence, motion (refused).

### Vessels through a slab (`vessel_volume`, `volume_flow`)

`vessel_volume.vessel_flow(layers, frames=16, profile="laminar", speeds=None, jet=None, heartbeat=None,
inflow=True)` follows the vessels of a stack of layers as tubes and gives a `VolumeFlow`, the `flow=` of
the [volume scans](scanner-twin.md#flowing-blood-in-a-volume). Speeds, waveforms and profiles are those
of the table above, all **assumptions**. Two kinds of tube flow:

* the vessels that the anatomy draws through the layers: `aorta`, `vena_cava`, `anterior_cerebral` and
  `sagittal_sinus`. In the reference layer (`layers // 2`), and so in a slab of one layer, the velocity
  through the layer is that of `vessel_velocity` to the bit;
* the vessels painted along a path of points in mm, in any direction: `paint_vessels(layers, {name:
  Path(points_mm, radius_mm)})`, with a `Vessel` for a new name in `speeds`. A brain needs
  `add_cerebral_paths(layers)`, which paints the four vessels of `add_cerebral_vessels` as tubes in space.
  Those that meet no cell of the layers are left out and named in `record["vessel_paths_left_out"]`.

Blood stays at its place `u` in a section of scale `rho` and moves with `w(t) g(u) / rho^2` along the path
and `rho' / rho` of that away from the axis, a field without divergence with one volume flow in every
section. `Jet(vessel, narrowing, centre_mm=None, length_mm=30)` is a stenosis with `rho = 1 - narrowing
cos^2` over `length_mm` about `centre_mm` along the path (default its middle); its speed follows from the
flow, so `peak_cm_s` is refused.

A path may leave the slab through a face or the field of view through a side; every streamline enters at
its own place, so a tilted vessel is equally bright across its lumen at one height. Blood of a path that
begins inside the slab is in the steady state. The flow belongs to its layers and their painted vessels (`record["stack"]`), and a
scan of others refuses it.

Other blood rests and is named in `record["at_rest"]`: the chambers of the heart and the veins of the
liver. Refused: flow that reverses, tubes that meet, a path of which some blood leaves the slab and comes
back, and a painted vessel of fewer than 2 cells per diameter (the root of the cells of a section times
4 / pi; render a finer matrix or several thin layers to a partition). Not modelled: branches, moving walls, the longer way
round the outside of a bend, secondary flow.

| Checked on the grid (64 x 64 cells x 2, 16 layers) | |
| --- | --- |
| volume flow per layer, drawn vessels, also through a stenosis of 0.5 | constant to 1e-6 |
| the same, painted vessels, 12 mm radius, tilted or curved | within 5 % of the lumen's, 8 % through a stenosis of 0.4 |
| the cerebral vessels, 1.7 and 1.1 mm cells, 3 mm layers (2.2 to 5 cells per diameter) | within 4 % |
| the middle cerebral arteries below their bend, 3.1 mm cells, 6 mm layers (1.2 cells; refused) | 22 % too low |
| rms divergence x radius / speed: tilted, curved, stenosis of 0.3 | below 0.02, 0.08, 0.12 |

At 2 to 3 cells per diameter the flow through a section is right within 8 %, but the peak speed on the
grid is not that of the axis: the median is 0.82 to 1.02 of it, and 0.55 at worst for a vessel in the
plane.

## Phase contrast

The `phase_contrast` sequence family is a spoiled gradient echo of one slice, or with `partitions` of a
slab, with a pair of lobes of opposite area after the excitation. It changes a first moment and no other. `venc_state="encoded"`
and `"reference"` differ by `-1 / (2 venc)` on `venc_axis`, so the phase difference is
`pi v / venc` and velocities beyond `venc` wrap. `venc_reference="compensated"` (default) also nulls
the moments of all three axes at the central echo; `"opposite"` adds `+-1 / (4 venc)`. The lobes are
the shortest within the gradient limits; a `venc` that does not fit into `te_ms` is refused.

```python
from dataclasses import replace
from spectramr_io import patient_twin as pt
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.phase_contrast import acquire_phase_contrast, reconstruct_velocity
from spectramr_io.scanner_twin import ScannerCondition
from spectramr_io.vessel_flow import vessel_velocity

maps = pt.render_patient(pt.PatientSpec("abdomen", "healthy", 1), matrix=64, fov_mm=360.0, field_t=3.0)
maps = replace(maps, flow=vessel_velocity(maps, frames=8, heartbeat=Heartbeat(900.0)))
data = acquire_phase_contrast(
    maps, ScannerCondition(3.0, 4, coil_seed=0), matrix=(64, 64), venc_cm_s=150.0,
    tr_ms=20.0, te_ms=6.0, flip_deg=20.0, noise_seed=1, axes=("z",),
)
velocity = reconstruct_velocity(data)   # (phase, axis, y, x) cm/s; truth: data.velocity_cm_s
```

`data.kspace` is `(phase, encoding, coil, y, x)`, the reference encoding first; `data.venc_cm_s`
follows from the played moments; `data.velocity_cm_s` is the mean over the lumen of each voxel at the
excitation, unwrapped; `vessel_mask`, `blood_fraction`, `magnitude` (proton density), `record` and `noise_std`, the
noise level of every line `(phase, encoding, ny)`, come with it.
With a `heartbeat` each frame is one heart phase of an ideally gated cine (no variation within a
phase); without it there is one phase. Eddy currents and concomitant fields of the scanner leave
their background phase in the data; `reconstruct_velocity(..., background_order=, static=)` fits and
removes it with `pc_background`, `unwrap=True` runs `pc_unwrap`.

### A slab over the beat ("4-D flow", `phase_contrast_volume`)

```python
from spectramr_io.patient_volume import render_volume
from spectramr_io.phase_contrast_volume import acquire_volume_phase_contrast
from spectramr_io.vessel_volume import vessel_flow

spec = pt.PatientSpec("abdomen", "healthy", 1)
layers = render_volume(spec, matrix=64, fov_mm=360.0, slices=16, slice_mm=3.0, field_t=3.0)
flow = vessel_flow(layers, frames=8, heartbeat=Heartbeat(900.0))
data = acquire_volume_phase_contrast(
    layers, ScannerCondition(3.0, 4, coil_seed=0), flow=flow, matrix=(16, 64, 64), slab_mm=48.0,
    venc_cm_s=150.0, tr_ms=6.5, te_ms=3.5, flip_deg=12.0, noise_seed=1, dwell_us=8.0, pulse_ms=1.0,
)
velocity = reconstruct_velocity(data)   # (phase, axis, z, y, x) cm/s; truth: data.velocity_cm_s
```

The options and the result are those of a slice, with a partition axis: `kspace` `(phase, encoding,
coil, nz, ny, nx)`, the truth `velocity_cm_s` `(phase, axis, nz, ny, nx)`, `noise_std` `(phase, encoding,
nz, ny)`. `sampling`, bool `(nz, ny)` with a phase or a phase and an encoding axis in front, picks the
lines; a line has the samples and the noise of the full scan, the others are 0, and `data.sampling` holds
the pattern. `method="closed"` (default) is `scan_volume` with `ideal_spoiling`, `"played"` the sequence
engine: far slower, and exact about what a short TR leaves of the last echo.

The truth is the velocity at the place where the blood is **at the excitation**. The image shows blood
where it is when its place is encoded: along the readout it is displaced by `v_x TE` (2.8 mm for 80 cm/s
at 3.5 ms), along the phase and partition directions by the velocity times the time of those lobes, about
1 ms. A comparison voxel by voxel at the wall of a vessel in the plane sees this displacement.

Every heart phase is a whole scan at one phase of the beat; the slab is excited every TR through the beat,
and the history of the blood follows the beat. Not modelled: a scan whose heart rate varies, breathing.

Plug flow of 80 cm/s at an angle to the axes, no noise, 32 x 32 x 8 voxels: the decoded velocity is within
0.1 cm/s (rms per axis) of the truth inside the lumen when only the blood gives signal. The ringing of the
tissue around adds up to 1 cm/s for a vessel through the slab and 3.5 cm/s for one that crosses the scalp.
At the wall, a voxel weighs its velocities by their signal, so it differs from the mean that is the truth.

96 x 96 x 16 voxels, 4 encodings, 8 phases, 4 coils take 0.7 s and 0.7 GiB on a P100 (the first scan 3
to 4 s, which writes and reads the four sequences).

## Gas (`patient_susceptibility`)

`patient_b0(spec, ...)` is the off-resonance in Hz of a slice from the susceptibility of the lungs, the gas
in stomach, colon and rectum and the air outside, for `ScannerCondition.b0_hz`: a dipole convolution on a
coarse stack (5 mm), with a polynomial shim in the slice. Tissue is -9.4 ppm relative to air and lung
-2.4 ppm (assumptions).

A field that changes across a voxel also takes signal from it. `ScannerCondition.b0_spread_hz`, `(3, h,
w)`, is that change along x, y and z; a sample at net dephasing time `tau` keeps `prod sinc(spread tau)`,
the mean phase factor of a linear field over a box. So a gradient echo and echo planar lose signal at TE, a
spin echo only away from its echo centre. `intravoxel_spread(b0, through)` gives it from a field map:
across one cell of the object grid in plane (the scan already sums the variation between cells) and across
the whole slice (`patient_b0_spread`), which a 2-D scan does not resolve. In `scan`, `play`, `play_volume`
and `scan_volume`; None changes nothing. Checked against plays of the same object at evenly weighted field
offsets (3e-4 of the signal maximum: gradient, spin, fast spin and planar echo) and closed-form scans
(1e-3). A balanced steady state is approximate: within 0.04 percent of the maximum at a spread of 60 Hz
and 1 percent at 200 Hz (TR 8 ms).
Limits: the field is computed on 5 mm cells and interpolated, so the gradient at a gas boundary is smoothed
and the loss there is a lower bound; the slice is taken as a box; no tissue T2' is assigned (none with a
source was found), and `play` takes your own as `t2_prime_ms`.

`volume_b0(spec, slices=..., slice_mm=...)` is the field of a slab, `(slices, h, w)`, with a shim that also
has terms along z.

## Measured brains and tumour growth

A measured image, rather than measured maps, goes through `docs/measured-object.md`.

`measured_maps.measured_brain` turns measured T1, T2 and proton density of a brain slice into
`TissueMaps`: classes from T1 thresholds, ADC as one table value per class (an assumption), chemical
shift 0. `tumour_growth.grow_tumour` solves `du/dt = div(D grad u) + rho u (1 - u)` on any brain
`TissueMaps`, with no flux into CSF or out of the brain, and `with_tumour` maps the density `u` to
tissue. The result is SIMULATED.

Defaults: `rho` 0.012 per day and a mean `D` of 0.13 mm^2/day for high-grade glioma, with a
white-to-grey ratio of 5 that the source calls a first approximation (Swanson et al. 2002,
doi:10.1038/sj.bjc.6600021). Oedema at `u = 0.16` and rim at `u = 0.80` are imaging edges
hypothesised by Swanson et al. 2008 (doi:10.1038/sj.bjc.6604125); the core at 0.95 is an assumption.
Mass effect and treatment are those of `patient_course`; stacks are described above. Both modules are torch operations and run on the device of
their tensors.

`fields=GrowthFields(d_scale, rate, rate_u)` gives coefficients that vary in space: `d_scale` (> 0)
multiplies the tissue's `D`, so CSF and the outside stay closed, and the reaction is
`(rate + rate_u u) u (1 - u)`. Zero stays zero, densities stay in [0, 1] and the step follows the
largest values. With treatment `rate_u` must be 0; growth and kill are then solved exactly per step,
cell by cell. `growth_step.advance_torch` with these fields is differentiable; `rho` in the record of
such a run is not the published rate.

`law=GrowthLaw(rate, diffusion)` gives the reaction and the diffusivity as tables over `u` in [0, 1]:
the reaction becomes `rho u (1 - u) rate(u)` and `D` is multiplied by `diffusion(u)` at each face.
Tables of ones are the logistic law. The kernel serves the law on the GPU; with tensors that require
gradients the torch path runs. `patient_course.course(..., law=...)` takes it for a tumour. Treatment
is applied after each step. No law in the library was fitted to data.

### Heterogeneous growth (`heterogeneous_growth`)

`grow_heterogeneous(maps, site, days, params, growth, seed=...)` draws the fields from `seed`: log-normal
`D` scale and rate (`sigma`, correlation `length` in mm), on a 2 mm lattice that is interpolated onto
the maps (3-D on a stack), so one seed is one tumour at every grid. `tissue_density` moves its rim and
core levels onto `DENSITY_KNOTS` before `with_tumour`. `patient_course.course(..., growth=...)` uses it
for a tumour, with or without treatment.

The defaults of `HeterogeneousGrowth` were fitted to the shapes of 2-D lesion masks at one time point:
shape only, the time scale stays the published `rho` and `D`. They do not reproduce real masks: a
classifier still tells them apart. Satellite seeds (a Poisson number round the first; in 3-D in any
direction, though fitted in-plane) are on by default. `sigma_fine`, a second and shorter field, did not
help and is off.

`draw=k` draws another set of fields and satellites for the same seed. `first_visible` takes the first
of 9 draws whose tumour reaches the visible density, so a patient labelled with a tumour is drawn **on
condition that the tumour is visible**. A course keeps the draw of a tumour its maps already hold
(`tumour_redraws` in their record). A tumour it seeds is redrawn only if no visit would show it: one
invisible at an early visit is a young tumour. The record says `redraws`.

### Growth in three dimensions

`grow_tumour` steps a stack `(z, y, x)` as one body: the in-plane step, then substeps of diffusion
through z with the same `D` at each face (and the same `law`), so CSF, gas and the organ's edge stop
cells in z as they do in plane. The planar front of the logistic equation travels at `2 sqrt(D rho)`;
a grown ball lags it by the curvature term, and the tests hold it between 0.85 of the curved front and
the planar one (`rho` 0.05 per day, `D` 0.3 mm^2/day, 2 mm cells). The torch path (`growth_step`) also
steps a batch `(batch, z, y, x)`.

## A grown lesion in a moving organ (`lesion_carry`)

A lesion grown at rest is cut into any slice at any breathing or heartbeat phase:
`rest_points(rest_record, phase_record, x, y, z)` gives, for points of the phase, the rest point of the
same tissue, and `sample_density(density, origin_mm, spacing_mm, x, y, z)` reads the grown density
there (trilinear, 0 outside). `cell_positions` gives the millimetre positions of the cells.

The maps of the displacement are those of the twins' geometry, read from the records of the two
renders: the abdomen moves rigidly with the liver centre; the heart follows the ventricle wall (radial
and long-axis scaling of the wall, rigid outside it); brain and prostate do not move. The change of
the ventricle's cross-section along the cardiac cycle is left out. The knee has no motion model and is
refused. The density is carried, not the tissue under it: a voxel keeps its cells, and the conservation
of the lesion's volume is as good as the map's own.

## One patient at every resolution (`growth_grid`)

`random_site` picks among the cells it is given, so the same seed lands elsewhere at another matrix,
and growth on coarse cells draws another outline. To keep one patient, render it with
`grid_cells(fov_mm)` cells (at most `GRID_MM` = 1 mm) and `oversample=1`, apply `course` or
`grow_tumour` there, and pass the result to `sample_maps(maps, shape)`, which averages over each
object cell (T1, T2, ADC and ppm weighted by PD) and never copies the nearest cell.

Convergence, 8 synthetic brains, outline at density 0.16 on days 200 to 400, sampled to 2 mm and
compared with a 0.33 mm grid (median / minimum Dice): 0.5 mm 0.988 / 0.972, 0.75 mm 0.981 / 0.963,
1 mm 0.976 / 0.961, 1.5 mm 0.970 / 0.936, 2 mm 0.942 / 0.891, 3 mm 0.922 / 0.861.

One course item of three states, V100, matrix 64 / 128 / 256: 0.031 / 0.033 / 0.041 s on the object
grid, 0.085 / 0.111 / 0.111 s on the 1 mm grid; one CPU thread 0.065 / 0.32 / 2.95 s against
0.31 / 0.44 / 0.76 s.

A slice has no through-plane extent: its tumour and lesions are drawn in the plane only. A `Slab`
is grown or drawn as one body through its layers and sampled layer by layer, so a thick slice holds
the average over its thickness.

## Lesions with any mask (`lesion_insert`)

`insert_lesion(maps, mask, kind=...)` puts a lesion where `mask` is, into any maps: synthetic or
measured. `mask` is a real segmentation or `irregular_mask(maps, centre, radius_mm, seed=...)`, a
SYNTHETIC disc whose radius carries five random harmonics. `kind` is one of `lesion_insert.KINDS`;
the values are the 3 T lesion ratios of the tissue table at every field (an assumption away from 3 T),
on the median white matter (MS, tumour), the median cartilage or fluid (knee), or the tissue underneath
(stroke). The acute stroke T2 is that of 4.5 h (assumption). The edge is Gaussian, `edge_mm` 1 by
default.

## Disease over time (`patient_course`)

`growth=HeterogeneousGrowth()` (tumour only) grows the course with per-patient fields, see above.

`course(maps, days, kind=..., treatment=None, seed=...)` returns one `TissueMaps` per day. `maps` is any
starting object; a lesion it already holds is where a tumour or infarct starts, with white matter
assumed to lie under it. SIMULATED: it predicts no patient, and every time, rate and size below that
names no source is an assumption.

* **tumour**: the reaction-diffusion growth below, from a 2 mm seed in white matter. Half of the added
  cell area (the integral of the density) displaces tissue radially: `r^2 = r0^2 + area/pi`, whose
  Jacobian is 1, so tissue outside keeps its area. Skull and scalp do not move; what is pushed into them
  is lost, the outer CSF first. Ventricles are not preferentially compressed.
* **treatments** (tumour only, `patient_treatments.TREATMENTS`): `radiotherapy` leaves
  `exp(-alpha d - beta d^2)` of the cells per fraction (60 Gy in 30 fractions [42], alpha/beta 10 Gy [43],
  alpha 0.03 /Gy assumed), `chemotherapy` kills at a constant rate on 5 of 28 days [42] (rate assumed),
  `surgery` turns the tissue of density 0.8 and above, plus `margin_mm`, into a fluid cavity.
* **stroke**: ADC, T2, T1 and PD run between the table's stage ratios. ADC is 0.58 from 1 h to day 4,
  1 at day 10 (pseudo-normal) and 1.48 from day 90; T2 follows the hourly slope to 9 h and rises to the
  chronic ratio. From day 30 to 90 the deepest 30 percent of the lesion becomes a fluid cavity. The knot
  times and the cavity share are assumptions.
* **multiple_sclerosis**: 3 to 8 new lesions of 2 to 6 mm radius with onsets over a year. Each grows and
  is labelled `ms_enhancing` for 28 days, then shrinks to 60 percent with a time constant of 56 days
  (assumptions). Lesions the maps already hold stay.

### Courses, lesions and uptake on several slices

`course`, `insert_lesion`, `uptake`, `irregular_mask` and `random_site` also take a sequence of slices
(`render_volume`; their `slice_mm` is the spacing) or a `Slab` (spacing: its thickness over its layers),
and give back the same type. Cells are then `(z, y, x)`, masks three-dimensional and the lesion one body:
tumour cells diffuse through z with the same `D`, the mass effect keeps volume
(`r^3 = r0^3 + 3 V / (4 pi)`), an infarct is one region and MS lesions are balls. No cells leave the first
or last slice. The in-plane step of the growth is that of one slice and the layers diffuse in substeps of
their own, so a stack that is uniform in z grows exactly as its slice does. A tumour grown from a seed
spreads in three directions, so it is smaller in a volume than on the single slice, which is a
cylinder. A coarse slice spacing makes the z direction coarse too.

## Tensors and contrast uptake (`tissue_micro`)

`diffusion_tensor(maps, seed)` gives a `(ny, nx, 3, 3)` tensor in the Pulseq axes with trace
`3 adc`: eigenvalues `adc (1 + 2k, 1 - k, 1 - k)` with `k` per tissue (`ANISOTROPY`, assumptions; white
matter 0.5, a fractional anisotropy of 0.71). The principal direction is a SYNTHETIC field that varies
smoothly; it is not anatomy. `adc_along(tensor, b_tensor)` is `tr(B D) / tr(B)`, the map to put in
`adc` before a scan with that b-tensor. Its mean over three orthogonal directions is the scalar ADC.
The twins themselves stay scalar.

`uptake(maps, minutes, dose)` shortens T1 and T2 by `r C_t` with the extended Tofts model and the
biexponential plasma input of [44]. `PERMEABILITY` (Ktrans, v_e, v_p per tissue) and `RELAXIVITY`
(gadoterate by field, of the order of [45], not re-read) are assumptions. Maps of a tumour rendered with
`contrast_agent` are refused.

## Perfusion (`tissue_flow`)

Every value here is an **assumption** (`PERFUSION`, `CBF`, `D_STAR` = 10e-3 mm^2/s, blood T1,
labelling efficiency, partition coefficient).

* **IVIM** [46]: `S(b)/S(0) = (1 - f) exp(-b D) + f exp(-b D*)`. `ivim(maps)` returns the tissue and
  blood pools as a `Slab`, whose layers `scan` adds, so every b-value of a sequence is exact; apply it
  last. `ivim_adc(maps, b)` is the apparent ADC map at one b, for `play` and for volumes. With `f = 0`
  both leave the maps as they were. Blood takes the tissue's T1 and T2.
* **pCASL** [47]: `asl_pair(maps, label_s, delay_s)` returns control and label maps, the label lacking
  `dM = 2 alpha f T1b exp(-PLD / T1b) (1 - exp(-tau / T1b)) M0 / lambda` in proton density (1.5 and 3 T).
  All blood is assumed to have arrived, and the readout's saturation is that of tissue: exact for a long
  TR only.
* Through-slice inflow (time of flight) is `blood_flow`.

## Volumes (`patient_volume`)

`render_volume(spec, matrix=..., fov_mm=..., slices=..., slice_mm=..., field_t=..., device=...)` returns
one `TissueMaps` per slice; slice `slices // 2` is at the reference height and equals `render_patient`
bit for bit. MS lesions, infarcts and tumours are 3-D bodies that end away from their centre; an
infarct stays inside the tissues of its territory, so its area can be larger off centre where the
centre slice cuts a ventricle. A knee defect is round in a volume (its arc shrinks with height), while
`render_patient(slice_index=...)` keeps the same arc on every slice it cuts, as before. A volume
reaches 60 mm (brain), 30 mm (knee) or 160 mm (the rest) from the reference slice. Slices are point samples.
`offset=k` moves the whole stack by `k` slices, so that a slab about another height can be rendered.

### Knee ADC and the low-field knee

A knee has no ADC map unless `PatientSpec(..., knee_adc=True)`: muscle 1.5, marrow 0.5, cartilage
1.3, meniscus 1.1, fluid 2.8 (1e-3 mm^2/s), fat 0. All are **assumptions** (no source was read; water at
37 C diffuses at about 3.0, an upper limit for joint fluid). A degenerated or lost cartilage takes the
value of its host.

A knee is rendered at 0.006 to 3 T. Below 3 T each tissue's T1 is the 3 T value times `(B0 / 3 T)^n`,
with `n` = 0.4203 for muscle and 0.1743 for fat (Bottomley [35]), borrowed for cartilage and meniscus
(muscle) and marrow (fat), and 0 for fluid (the borrowed exponents are assumptions). T2, PD and ADC are
held. A lesion keeps its 3 T ratio to the host at every field, below 0.1 T too; none was measured there.
No knee value was measured at low field.

## What the stages can show

Acute stroke is mainly a diffusion change. At 3 h the b = 0 signal (TR 4000, TE 90 ms) is within
about 12 percent of the mirrored tissue: without diffusion weighting it is nearly invisible. This
holds only for early lesions. At 9 h the ratio is about 1.17, and [29] reports 1.63 within 12 h;
the sources disagree and the twin follows the T2 slope of [26]. Subacute and chronic lesions are
bright at b = 0; subacute ADC is near normal (pseudonormal) and chronic ADC is raised, so their
brightness at b = 1000 is T2 shine-through.

## Simplifications

* The rendered ADC is a scalar; anisotropy exists only through `tissue_micro`, perfusion only through
  `tissue_flow`. Blood flows only through `blood_flow` (one velocity) and `patient_motion.blood_outflow`.
* Territories are sectors bounded by straight lines, not the arterial atlas [12].
* A chronic stroke shows no tissue loss. Tumour oedema does not infiltrate the cortex.
* Enhancement exists only as a change of T1. No haemorrhage or calcium.
* Maps are point samples of the object grid; there is no slice profile.

## Values

`tissue_table()` is the list, with one status per value: **source** (read in the named reference),
**derived** (computed here from one), **extrapolated** or **assumption** (no source found). Lesion values are ratios
to the normal tissue of the same study, applied to the patient's host value. The 3 T lesion ratios
are used at every field. Each patient varies its tissue values by 4 percent (clipped at two deviations).

The assumptions, in one place: CSF ADC; PD of cartilage, meniscus, marrow and fluid; T1 and PD of
all stroke stages; PD of tumour compartments; the rim's change of 1/T1 by 1.5 per second with
contrast agent; fat and marrow at -3.4 ppm; ADC 0 for fat; knee ADC (only with `knee_adc`); no
signal from cortical bone and air; fat values away from 3 T; the 4 percent variation; every
shape, size and folding range. The `tissue_cv` of a spec is the caller's assumption. In the trunk also all PD, the ADC of every tissue but the peripheral
zone, T1 and T2 of lung, spleen, bowel, urine and the transition zone, and the values of the oedema
around an infarct, of a liver lesion and of a fatty liver's water.

### Field strength

A brain is rendered at 0.006 to 11.7 T, the others at 0.006 to 3 T (see below). `tissue_table(field_t)` lists T1 and T2 at one
field, and `record["relaxation_status"]` gives the weakest status used.

| T1 / T2 in ms | 0.05 T | 0.064 T | 1.5 T | 3 T | 7 T |
|---|---|---|---|---|---|
| white matter | 275 / - | 290 / 81 | 646 / 72 | 832 / 79.6 | 1126 / 37 |
| grey matter | 327 / - | 332 / 108 | 1197 / 95 | 1331 / 110 | 1939 / 43 |
| CSF | 3695 / 1584 | - | 4300 / 2000 | 4300 / 2000 | 4300 / 1050 |

Between two fields the value is a power law through them (`derived`). Outside, T1 follows the exponent
of [35] below and [16] above, and T2 is held below and falls as in [40] above (`extrapolated`): no
in-vivo brain T1 or T2 was found at 6 mT, 0.1 T or 11.7 T. Sources: 0.05 T [36], 0.064 T [37] for T1 and
[38] for T2, 7 T [39] for T1, [40] for T2 (two people), [41] for CSF T2.

The T2 values come from different sequences: white matter T2 rises from 1.5 T to 3 T here, while every study
that measured both fields with one method finds a fall. No lesion T1 or T2 was found at 64 mT, so a
lesion there carries the ratios of 3 T, which is an assumption.

Weakest entries: the subacute T2 ratio is derived from signal at about 30 days at 1.5 T; the
indexed abstract of [14] prints its two T2 values against conflicting tissue names, and the
assignment already used by this library is kept; [19] was read in a secondary table and [20] is
itself a secondary table.

## References

* [12] C.-F. Liu et al., Sci. Data, 2023, doi: 10.1038/s41597-022-01923-0.
* [14] Wansapura et al., J. Magn. Reson. Imag. 9(4):531-538, 1999.
* [15] Helenius et al., AJNR 23(2):194-199, 2002.
* [16] Rooney et al., Magn. Reson. Med. 57(2):308-318, 2007, doi: 10.1002/mrm.21122.
* [17] Hopkins et al., Magn. Reson. Med. 3(2):303-311, 1986, doi: 10.1002/mrm.1910030214.
* [18] Wright et al., MAGMA 21:121-130, 2008, doi: 10.1007/s10334-008-0104-8.
* [19] Stanisz et al., Magn. Reson. Med. 54(3):507-512, 2005, doi: 10.1002/mrm.20605.
* [20] Pazahr et al., Invest. Radiol. 58(1):88-98, 2023, doi: 10.1097/RLI.0000000000000896.
* [21] Mittal et al., Pol. J. Radiol. 84:e549-e564, 2019, doi: 10.5114/pjr.2019.91375.
* [24] Hagiwara et al., AJNR 38(2):237-242, 2017, doi: 10.3174/ajnr.A4977.
* [25] John et al., Front. Neurosci. 18:1384073, 2024, doi: 10.3389/fnins.2024.1384073.
* [26] Damion et al., Phys. Med. Biol. 64(9):095016, 2019, doi: 10.1088/1361-6560/ab1442.
* [27] Schlaug et al., Neurology 49(1):113, 1997, doi: 10.1212/WNL.49.1.113.
* [28] Lansberg et al., AJNR 22(4):637-644, 2001.
* [29] Srivastava et al., J. Med. Phys. 33(4):162-170, 2008, doi: 10.4103/0971-6203.44479.
* [30] Pirkl et al., Neuroradiology 63(11):1831-1851, 2021, doi: 10.1007/s00234-021-02703-0.
* [31] Durand-Munoz et al., Insights Imaging 10(1):36, 2019, doi: 10.1186/s13244-019-0724-8.
* [32] Koller et al., J. Clin. Med. 9(4):1202, 2020, doi: 10.3390/jcm9041202.
* [33] Filippi et al., Brain, 2019, doi: 10.1093/brain/awz144.
* [35] Bottomley et al., Med. Phys. 11(4):425-448, 1984, doi: 10.1118/1.595535.
* [36] O'Reilly and Webb, Magn. Reson. Med., 2022, doi: 10.1002/mrm.29009.
* [37] 64 mT multicentre T1 study, Imaging Neurosci., doi: 10.1162/imag.a.916.
* [38] Jordanova et al., MAGMA, 2023, doi: 10.1007/s10334-023-01095-x.
* [39] Wright et al., MAGMA, 2008, doi: 10.1007/s10334-008-0104-8.
* [40] Zhu et al., Proc. ISMRM 2014, 3208 (abstract, no doi).
* [41] Spijkerman et al., MAGMA, 2018, doi: 10.1007/s10334-017-0659-3.
* [42] Stupp et al., N. Engl. J. Med. 352(10):987-996, 2005, doi: 10.1056/NEJMoa043330.
* [43] Rockne et al., J. Math. Biol. 58:561-578, 2009, doi: 10.1007/s00285-008-0219-6.
* [44] Tofts and Kermode, Magn. Reson. Med. 17(2):357-367, 1991, doi: 10.1002/mrm.1910170208.
* [45] Rohrer et al., Invest. Radiol. 40(11):715-724, 2005, doi: 10.1097/01.rli.0000184756.66360.d3.
* [46] Le Bihan et al., Radiology 168(2):497-505, 1988, doi: 10.1148/radiology.168.2.3393671.
* [47] Alsop et al., Magn. Reson. Med. 73(1):102-116, 2015, doi: 10.1002/mrm.25197.
* [48] de Bazelaire et al., Radiology 230(3):652-659, 2004, doi: 10.1148/radiol.2303021331 (abstract
  read; its spleen and prostate values were not, so those in the table are assumptions).
* [49] Panda et al., Invest. Radiol. 54(8):485-493, 2019, doi: 10.1097/RLI.0000000000000569.
* [50] Kali et al., Circ. Cardiovasc. Imaging 7(3):471-481, 2014,
  doi: 10.1161/CIRCIMAGING.113.001541 (canine).
* [Maceira 2006] Maceira et al., J. Cardiovasc. Magn. Reson. 8(3):417-426, 2006, doi: 10.1080/10976640600572889 (tables 5 to 8).
* [Meyer 2017] Meyer et al., PLoS One 12(6):e0179011, 2017, doi: 10.1371/journal.pone.0179011 (table 2).
* [Ko 2005] Ko et al., J. Korean Med. Sci. 20(1):20-25, 2005, doi: 10.3346/jkms.2005.20.1.20 (abstract read).
* [Nunan 2010] Nunan et al., Pacing Clin. Electrophysiol., 2010, doi: 10.1111/j.1540-8159.2010.02841.x,
  as table 6 of Shaffer and Ginsberg, Front. Public Health 5:258, 2017, doi: 10.3389/fpubh.2017.00258.
* [Contijoch 2016] Contijoch et al., Circ. Arrhythm. Electrophysiol., 2016,
  doi: 10.1161/CIRCEP.115.003520 (table 1).
* [van den Berg 1994] van den Berg et al., Clin. Sci., 1994, doi: 10.1042/cs0860531 (abstract read).
* [Hamilton-Craig 2021] Hamilton-Craig et al., Tomography, 2021, doi: 10.3390/tomography7030029.
* [Kawel-Boehm 2020] Kawel-Boehm et al., J. Cardiovasc. Magn. Reson. 22:87, 2020, doi: 10.1186/s12968-020-00683-3.
* [Muehling 2007] Muehling et al., Int. J. Cardiol., 2007, doi: 10.1016/j.ijcard.2006.08.036 (abstract read).
* BrainWeb, MRISIM tissue MR parameters, https://brainweb.bic.mni.mcgill.ca/tissue_mr_parameters.txt
  (no field strength stated).

Reference numbers follow the project's ideation list. The geometry and code are original; no
phantom, atlas or third-party code is included.
