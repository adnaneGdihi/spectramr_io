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
abdomen, 3 mm for the knee, the prostate, the shoulder and the hip, 4 mm for the breast, the lumbar spine, the neck,
the fetus and the female pelvis, 8 mm for the heart and the thorax. With a [detail](patient-structure.md#more-of-an-anatomy-patientspecdetails) that lies outside
these slices `slice_index` reaches as far as a volume does. All shape and folding ranges are
assumptions.

* **brain** (0.006 to 11.7 T): axial, at the lateral ventricles. Scalp fat, skull, CSF, folded
  cortex, white matter, thalami, caudate, lentiform nuclei, ventricles, a superior cerebellum and
  brainstem behind the thalami (drawn on every slice, more superior than in a real head).
  Length and width differ between patients, the height does not: the pial surface reaches 59 mm above the
  reference slice in all of them, so that a skull holds 1414 ml on average, the mean of men and women in 10.1002/brb3.3619 (the spread of
  the study is 125 and 86 ml). `PatientSpec(head_height_cv=HEAD_HEIGHT_CV)` draws it, normal and clipped at
  two deviations, by stretching the head with everything in it along z. 0.05 is the pooled spread of the height
  of the brain in Tang et al. 2010 (110.7 +- 4.5 mm and 106.3 +- 6.1 mm, 35 men each).
  Those are men of about 20 to 30 years only: women, children and older people are not covered by it. That the height is
  independent of length and width, and that skull and lesions stretch with it, are assumptions. The reference
  slice is the same for every height, so the option shows in volumes and in the other slices.
  `record["head_height_scale"]` holds the draw. Age and sex are an option of their own: [below](#age-and-sex-demographics).
* **knee** (3.0 T): sagittal through one femoral condyle. Femur, tibia, one cartilage thickness
  per surface (1.4 to 2.2 mm), meniscal horns, joint fluid, fat, muscle. The patella carries no
  cartilage and no tendon or ligament is drawn unless [asked for](patient-structure.md#more-of-an-anatomy-patientspecdetails). No knee ADC is sourced: `adc_known` is false
  unless `knee_adc` asks for the assumed values.

* **heart** (0.006 to 3 T): short axis. Both ventricles, papillary muscles, lungs, liver edge, aorta,
  spine, chest wall. Atria, valves and coronary arteries are [details](patient-structure.md#more-of-an-anatomy-patientspecdetails).
  `PatientSpec(lungs=LungBreath())` thins the lungs [as they fill](#lungs-that-fill-lungs).
* **thorax** (0.006 to 3 T): axial, the whole chest from the liver to the neck as a volume; [its own page](patient-chest.md) has it, its diseases and the thoracic aorta.
* **abdomen** (0.006 to 3 T): axial. Liver of two lobes with three vessels, spleen, kidneys with medulla
  and sinus fat, stomach and colon with gas on top, aorta, vena cava, spine. No gallbladder, ribs or small bowel.
  `PatientSpec(details=("pancreas",))` draws the pancreas in the fat between liver, great vessels and spleen; every other
  cell keeps its bits. It follows 0.6 of the liver's excursion (assumption). No duct and no splenic vein.
  `details=("true_shape",)` draws [all of it as a volume](#an-abdomen-and-a-pelvis-of-true-shape-true_shape).
* **prostate** (0.006 to 3 T): axial pelvis. Peripheral and transition zone, bladder, rectum with gas,
  femoral heads, pubic bones, sacrum. No seminal vesicles, urethra or capsule, and the bones of the hip go through the
  whole volume without an end; `details=("true_shape",)` has all of these.
* **female_pelvis** (0.006 to 3 T): axial, always of [true shape](#an-abdomen-and-a-pelvis-of-true-shape-true_shape). Uterus tilted to the
  front with lining, junctional zone, wall and cervix, two ovaries with follicles, bladder, rectum, bowel, vagina, bones and muscles.
* **breast** (0.006 to 3 T): axial, prone, both breasts. Glandular tissue as folded lobes with islands of fat,
  pectoral muscles, ribs, lungs, a heart without its parts, spine. The gland takes 45 to 80 percent of the width of the
  breast. No skin, ligaments, nipple, lymph nodes or implants; prone, so breathing does not move it.
* **lumbar_spine** (0.006 to 3 T): sagittal in the middle, x to the back and y to the feet, T11 to S2. Vertebral
  marrow in 1 mm of cortex, seven discs with nucleus and annulus, dural sac, cord with grey matter down to a conus
  between T12/L1 and L2, roots of the cauda equina as two bands, pedicles, joints, spinous processes, psoas and
  back muscles, aorta and vena cava beside the middle. One curve for the whole spine: the sacrum does not
  tilt more than it. No ligaments, endplates or basivertebral veins, unless [`true_shape`](patient-structure.md#true-shapes-true_shape) asks for them. The marrow is one species of water with the T1 and T2
  measured in L4: its fat share has no chemical shift here.
* **neck** (0.006 to 3 T): axial at the thyroid. Both lobes and the isthmus, airway with its cartilage, oesophagus,
  common carotid arteries (5.6 to 7 mm), jugular veins, sternocleidomastoid and strap muscles, vertebra, cord with
  its grey horns. Only the thyroid ends along z. No vertebral arteries, nerves or larynx without
  [`true_shape`](patient-structure.md#true-shapes-true_shape), and no lymph nodes of normal size.
* **shoulder** (0.006 to 3 T): oblique coronal, x to the side and y to the feet. Humeral head and shaft, glenoid,
  their cartilages (1.2 to 2 mm) and labrum, supraspinatus with its tendon (4.5 to 6 mm), deltoid and the other
  muscles as one, acromion, clavicle, joint fluid. The cuff is one cap of tendon round the head, without
  the borders of its four muscles. No biceps tendon, bursa or ligaments.
* **hip** (0.006 to 3 T): coronal through both joints, x to the patient's left, y to the feet, z to the front. Heads of the femur, necks at 119 to 127
  degrees to the shaft (123 +- 4 in 10.1016/j.crad.2019.06.032), trochanters, cups with their cartilage and fat pit, labrum, joint fluid, capsule, the bones of the
  pelvis, bladder, bowel, muscles as one with fat between them, the femoral vessels. Each layer of cartilage is 1.3 to 2 mm (assumption); a joint space of
  4.2 +- 0.9 mm was measured at the top (10.1136/ard.2003.018424), here it is 3.2 to 4.6. Both sides are mirror images, the necks lie in one plane without a turn to the front, and the
  sizes are those of no one sex. No nerves, no prostate or uterus. Give pixels of at most 0.8 mm to see the cartilage.
* **fetus** (0.006 to 3 T): axial in the mother, through the head of a fetus of 24 to 36 weeks that lies head down and faces her side. Womb,
  amniotic fluid, placenta on the front or the back wall, fetal skull, cortex (nearly smooth at 24 weeks, folded
  at 36), white and deep grey matter, ventricles, and a trunk, arms and legs of one tissue; the mother's
  spine, aorta, vena cava and bowel. The volumes follow the week, and `record["womb_ml"]` holds them: the placenta of [58] (334, 509 and 670 ml at 24, 30 and 36 weeks), the
  fetus of the weight of [59] at the density of a published relation of weight and volume, `1.031 V + 0.12` kg [60] (533, 1396 and 2612 ml), and 777 ml of fluid at every week, the
  mean of 22 to 39 weeks in [61]. They are drawn within 5 percent, the fluid within 12. The womb follows 0.4 of the liver's excursion (assumption). The fetus does not
  move by itself. Its shape is an assumption: the trunk is some 10 percent too wide at 36 weeks, as the limbs are short and thick, and the brain large at 24. The wall of the womb is 7 mm
  everywhere (assumption), and its lower end, the neck of the womb, is not drawn. No cord, cerebellum or twins; the organs in the trunk are a [detail](patient-structure.md#more-of-an-anatomy-patientspecdetails).

All sizes of the last six are assumptions, but for the carotid arteries (those of `carotid_net`), the volumes in the womb and the angle of the hip. No atlas or
measured shape was used.

Outside the brain T1 is the 3 T value times `(B0 / 3 T)^n` and T2 is held: `n` is 0.275 for liver and
renal cortex (the ratio of 3 T to 1.5 T in [48]; borrowed for spleen and medulla), 0.423 for blood [19],
and that of muscle, an assumption, for the rest.

### An abdomen and a pelvis of true shape (`true_shape`)

`PatientSpec("abdomen", "healthy", 3, details=("true_shape",))` and the same for `prostate` draw organs that begin, end, bend and join
along z, for 150 mm on both sides of the reference slice. `female_pelvis` is drawn so without a detail, up to 160 mm, and every disease below that needs such an organ
turns the detail on by itself. Without it an abdomen and a prostate keep their bits.

| Part | What is drawn |
|---|---|
| wall | an outline with a waist, ribs that run down to the front with their cartilage, muscles, vertebrae with discs, arches and processes, psoas and back muscles |
| liver | right lobe with a dome, left lobe, a flat underside, hepatic veins that meet the vena cava, the portal vein with two branches |
| bile | a gallbladder at the underside of the liver and the common duct down to the duodenum |
| kidneys | cortex, pyramids, sinus with fat and a pelvis, ureters, adrenals; the right one lower |
| pancreas, spleen | head, neck, body and tail with the duct; a spleen under the left ribs |
| gut | a stomach with a level of gas over fluid, duodenum, loops of small bowel, a colon round them |
| male pelvis | gland with zones, urethra, capsule and bundles, seminal vesicles, bladder with its wall |
| both pelves | sacrum, coccyx, hip bones, symphysis, femoral heads and necks in their cartilage, gluteal, obturator, levator and thigh muscles, vessels, rectum |

| Volume | Drawn on average | Published mean, women / men |
|---|---|---|
| liver without its vessels | 1570 ml | 1355 / 1636 ml, 10.1097/rli.0000000000000941 |
| spleen | 170 ml | 146 / 202 ml, the same |
| both kidneys | 280 ml | 270 / 324 ml, the same |
| pancreas | 80 ml | about 86 / 99 ml, the same |
| prostate | 27 ml | 18.7 to 41.3 ml, by age, 10.1111/bju.70169 |
| uterus with cervix | 70 ml | 62 +- 37 ml, 10.3389/fmed.2026.1765600 |
| one ovary, lining | 6 ml, 6 mm | 7 ml, 6.1 mm, the same |

An abdomen has no sex. Breathing carries the liver, spleen, stomach and gallbladder whole, the kidneys and the pancreas by 0.75 and 0.6 of it, and leaves bones and pelvis
(assumptions). ASSUMPTIONS and limits: every place, angle and outline; a normal position of every organ (no variants, no malrotation); bowel without content that moves;
mesentery, lymph nodes, nerves, renal and mesenteric arteries and fallopian tubes are not drawn; ligaments of the uterus are two short bands; the lining is that of the middle of a cycle and does not follow it.

## Age and sex (`demographics`)

```python
from spectramr_io.demographics import Demographics

patient = pt.PatientSpec("brain", "healthy", seed=3, demographics=Demographics(age=72, sex="female"))
heart = Heartbeat(900.0, filling=Demographics(72, "female").filling())
```

A brain takes three factors on what its seed draws, so the same seed at two ages is one person who grows older. They come
from regressions of 300 healthy adults of 21 to 85 years at 3 T (10.1002/brb3.3619), with `a` the age:

| | Male | Female |
|---|---|---|
| Volume inside the skull, ml | 1503 | 1326 |
| Brain, percent of it | 85.0 + 0.211 a - 0.0036 a^2 | 87.1 + 0.192 a - 0.0033 a^2 |
| CSF, percent of it | 15.1 - 0.224 a + 0.0036 a^2 | 12.9 - 0.193 a + 0.0032 a^2 |

* The head scales, but for the thickness of the cortex and the width of lesions, by the cube root of the first row over the mean of the sexes: 1.020 and 0.979.
* The surface of the brain moves in from a skull that stays, by the cube root of the second row over its value at 30 years.
* The ventricles widen so that their area grows by the third row over its value at 30 years. With `dementia` both widen them, up to 2.7 times
  the drawn width (assumption).

ASSUMPTIONS: the patient drawn without the option stands for 30 years and the mean of the sexes; the ventricles grow
as all of the CSF does, although large ones grow faster than the folds; the shape is that of an adult of 30 years. The spread
between people of one age is that of the seed.

T1 and T2 of an adult do not change with age unless `Demographics(..., ageing=0.03)` says by which share they rise in every ten years after 60;
the number is yours, since none was found. One study at 3 T found them nearly constant up to about 60 years and rising after
(10.1097/RLI.0000000000000720), another no difference between age groups from 56 to 98 years (10.1002/brb3.2449). No numbers were
taken from either. White-matter lesions of old age are not added; `also=` can give a patient a disease.

**Children.** From birth at term to 18 years the head and all in it is smaller, and T1 and T2 of the brain are longer:

* The inside of the skull has the median head circumference of the WHO growth standards (0 to 5 years) less the scalp and skull, 4.5 mm
  thick at birth and 11 mm in an adult: about 400 ml in a newborn boy, 1010 at one year and 1300 at five. The thickness, and the straight line from 5 to 18 years, are assumptions.
* White matter that has no myelin yet has a longer T1 and T2 than grey matter, so their contrast is inverted at birth. The factors at term
  are those between 40 weeks and an adult at 7 T (10.1002/mrm.30403), used at every field: T1 2.6 in white and 1.43 in cortical grey matter, T2 3.2 and 1.29.
  The last is derived from the ratio of white to grey R2 in newborns (10.1148/radiol.2352031769).
* 0.9 of the difference goes with a time constant of 0.35 years and 0.1 with 5 years. Two rates, and the fall in the first year, are published
  (10.1097/rli.0000000000000435, 10.1007/s00330-020-07194-w); the numbers are assumptions, one curve for all tissues.
* Assumptions: shares of brain and CSF as at 21 years, folds, thickness of the cortex and shape as in an adult, PD and ADC of an adult. No myelin front that moves from the
  centre outwards, no fontanelle, no preterm child.

**Heart** (20 to 70 years): `cavity` and `wall` of a `HeartFunction` (`Demographics.heart()`), so that the ventricle has on average the end-diastolic volume of its
sex, 155 or 123 ml, scaled by decade, and a mean wall of 7.2 or 6.0 mm (10.1186/s12968-020-00683-3). Not with `heart=` or a cardiomyopathy, which set the same sizes.
The filling is that of `Heartbeat(filling=...)`, from 25 to 75 years.

**Prostate** (18 to 85 years, male): the lengths of the gland follow a volume of 18.7 ml at 18 years and 41.3 at 89, with a growth of 0.10 ml a year at 18
(10.1111/bju.70169); the parabola between them is derived. The gland drawn without the option has about 50 ml.

Other anatomies are refused for want of a source used here, and so are ages above 85. `record["demographics"]` holds the age, the sex and the factors.
`PatientSpec(tissue_scale=(("white_matter", (1.1, 1.0, 1.0, 1.0)),))` puts factors of your own on T1, T2, PD and ADC of a tissue of `tissue_table`.

## Lungs that fill (`lungs`)

`PatientSpec("heart", "healthy", 3, lungs=LungBreath(rest_ml=2800, tidal_ml=500))` keeps the mass of the lungs while they fill: at the breath `b` their
proton density is `rest_ml / (rest_ml + b tidal_ml)` of that at rest. Both volumes are assumptions. T2* is held, since it did not differ between the ends of a quiet
breath at 1.5 and 3 T (10.1002/mrm.22829). `record["lungs"]` holds the volume and the factor. The outline of the lungs moves as without the option, so
the drawn area does not follow `tidal_ml`; the density is the same in the whole lung, without a gradient from front to back, and there is no ventilation signal.

## One body (`connected_body`)

```python
from spectramr_io.connected_body import Body, render_body

body = Body(3, parts=(pt.PatientSpec("abdomen", "liver_lesion", seed=3),))
(maps,) = render_body(body, matrix=(480, 240), fov_mm=(960, 480), field_t=3.0, plane="coronal", centre_mm=(0, 0, 165))
```

One person from the pelvis to the head, for a field of view that covers neighbouring anatomies in an axial, coronal or sagittal plane. The body has one frame in mm: x to the
patient's left, y to the back, z to the head, with its origin on the midline in the reference slice of the abdomen (about the first lumbar vertebra).

| Anatomy | Reference slice at z | Fills z |
|---|---|---|
| prostate (pelvis), `true_shape`, `joined` | -220 | -300 to -110 |
| `female_pelvis` in its place, `joined` | -156 | -300 to -110 |
| abdomen, `true_shape`, `joined` | 0 | -110 to 38, and above that what lies under the diaphragm |
| [thorax](patient-chest.md), `joined` | 190 | 38 to 340 |
| neck, `true_shape`, 45 mm further back | 380 | 340 to 460 |
| brain, with skull base and face, 45 mm further back | 560 | 460 to 635 |

Each anatomy is the patient of the same seed, and `parts` puts in one with a disease, details or an age; all diseases of a `thorax` go in. All tissues share the deviations of the seed.
The body is that of a man; a `female_pelvis` in `parts` makes it that of a woman, `Body(3, parts=(pt.PatientSpec("female_pelvis", "fibroid", 3),))`. Both pelves together are refused.

**One trunk** (`details=("joined",)`, which the body turns on by itself). The thorax draws all ribs, the lungs and the diaphragm down to 38 mm, below its last rib. It fills the room under the diaphragm with
a mark, and `render_body` puts there what the abdomen draws at that height: liver, stomach, spleen, kidneys and their diseases, moved with the chest. The abdomen has then no ribs or lungs of its own.
At the pelvis the abdomen draws the wings of the ilia, the psoas and the iliac vessels of the pelvis below it, and the pelvis draws the lower loops of the bowel of the abdomen.

**Joints** (`body_joints`). Both sides are drawn at the height of a joint and measured: the skin, and from front to back the windpipe, the aorta and the spinal canal. Within 60 mm (40 at the
neck) both are stretched in the plane until these agree; along y in pieces between them, along x by a scale that changes in straight lines between places 10 mm apart. Under the diaphragm the
chest alone is stretched, over 100 mm. Where the outline has a hollow, as between jaw and skull, the shared skin spans it. `record["joints"]` names what met. The mean distance
between the outlines on both sides of a joint, over 6 seeds in expiration and inspiration, and that when each anatomy drew its own organs:

| | Under the diaphragm | At the pelvis |
|---|---|---|
| ribs; hip bones | end above it (11 mm) | 1.5 mm (29) |
| lungs | end above it (69 mm) | |
| liver | 1.1 mm (14) | |
| spleen | 0.6 mm (8) | |
| stomach | below 0.1 mm (23) | |
| bowel with what it holds | below 0.1 mm (24) | 3.9 mm (17) |
| vessels | 0.6 mm | 4.9 mm (21) |
| muscle | 4.0 mm | 3.5 mm (8) |
| skin | 0.4 mm | 0.3 mm |

The liver of a body has 2150 ml on average, more than published means: it fills the whole dome of the chest, which is wider than that of the abdomen alone.

**Breath and beat.** Each anatomy draws a depth of breath of its own; a body breathes as deep as the least of them, so that diaphragm and liver move together. The heartbeat moves the chest.

**A `heart` instead of the thorax.** `Body(3, parts=(PatientSpec("heart", "infarct", 3),))` puts the anatomy `heart` in the place of the `thorax`: it has infarcts, a `HeartFunction` and coronary arteries,
which a thorax lacks. Its lungs, liver and vessels do not go on into the abdomen. Both together are refused.

**Vessels with flow.** `record["thorax"]["great_vessels"]` holds the courses of the great vessels in the frame of the body. `chest_layers` gives the chest of an axial stack as layers of a thorax, into which the nets
of [`aorta_anatomy`](patient-chest.md) and their diseases go:

```python
from spectramr_io.body_chest import chest_layers

chest = chest_layers(render_body(body, matrix=192, fov_mm=384, field_t=3.0, plane="axial", centre_mm=(0, 0, 190), slices=101, slice_mm=3, oversample=1))
net = thoracic_net(chest[0].record, seed=3)
painted = paint_in_chest(chest, {"thoracic_aorta": net})
```

A net ends with these layers. For the whole aorta, `trunk_layers` adds the abdomen down to 110 mm below its reference slice: `whole_aorta_net` then goes through the diaphragm, with the arteries of the organs. The pelvis keeps
the still iliac vessels that it draws. Coronal and sagittal slices take no net.

An axial slice is one scene, but a coronal or sagittal one is a scene for every row, built on the CPU. The median of 7 calls on 4 CPU threads (Xeon E5-2680 v4), oversampling of 2: 0.68 s for a coronal and 1.10 s
for a sagittal slice of 480 x 240, 0.05 s for an axial one of 240 x 240 under the diaphragm and 0.04 s elsewhere; before the trunk was joined 0.61, 1.05 and 0.03 s. More slices share the scenes, and
further calls for the same body, field and phase skip the 0.06 s of measuring the joints. On a P100 these are 0.53, 1.10 and 0.01 s, before 0.46, 0.92 and 0.01 s.

Limits: all heights are assumptions for an adult of about 1.75 m, and they do not follow age or sex, nor does a `female_pelvis` change the chest. Muscles step at a joint by the few mm of the table, and so do the
vertebrae at the pelvis. With a `heart` for the thorax nothing is joined: ribs, lungs, stomach, spleen and bowel step. The upper limbs are missing.
A fatty liver (two pools) and `interaction` are refused. `record["stations"]` holds the record of each anatomy, whose coordinates are those of that anatomy.

## Pathologies

| Pathology | Anatomy | Features | `severity` sets |
|---|---|---|---|
| `multiple_sclerosis` | brain | 3 to 20 ovoid lesions, 3 to 15 mm, periventricular (perpendicular to the ventricle), juxtacortical, infratentorial [33]; lesion 0 is on slice 0 | count and size |
| `stroke` | brain | one of ACA, MCA, PCA, vertebrobasilar, one side; acute (0 to 9 h), subacute, chronic | size |
| `tumour` | brain | necrotic core, enhancing rim, oedema in white and deep grey matter; radial mass effect (`midline_shift_mm`); `contrast_agent` shortens the rim T1 | diameter, 15 to 50 mm |
| `haemorrhage` | brain | a haematoma of the `stage` `hyperacute`, `acute`, `early_subacute`, `late_subacute` or `chronic`, with the values of `blood_products`, oedema and, unless chronic, mass effect (`midline_shift_mm`) | radius, 8 to 22 mm |
| `white_matter_disease` | brain | caps and bands along the lateral ventricles and up to 24 deep foci; a milder patient has a part of what the same seed has when severe | width of the bands, 0.5 to 7 mm, and foci |
| `cartilage_damage` | knee | 1 to 3 focal defects filled with fluid, degenerated cartilage around and below | depth (fraction of thickness) and width (4 to 20 mm) |
| `infarct` [50] | heart | a wedge of the LAD, LCx or RCA territory from the cavity outwards; acute with oedema around it, or a chronic scar. The wall keeps moving and a scar does not thin it unless the spec has a `HeartFunction` ("The work of the heart") | width and transmurality, 50 to 100 percent |
| `liver_lesion` | abdomen | one ball in the right lobe | diameter, 12 to 44 mm |
| `fatty_liver` | abdomen | fat in the whole liver, with the T1, T2 and chemical shift of fat; a `Slab` of water and fat, which `scan` adds. No volume | fat fraction, 5 to 35 percent |
| `liver_metastases` | abdomen | up to 14 balls anywhere in the liver | number, and diameters of 8 to 40 mm |
| `haemangioma` | abdomen | one lobulated body as bright as fluid on T2, anywhere in the liver | diameter, 10 to 56 mm |
| `cirrhosis` | abdomen | a smaller liver with a knobbly surface, up to 130 nodules, a large spleen, and ascites from a severity of 0.4 | all of them |
| `splenomegaly` | abdomen | a spleen up to several times its volume, which pushes the stomach. No label | volume |
| `gallstones` | abdomen | 1 to 7 stones that lie at the back of the gallbladder, nearly without signal | number and size, the largest 9 to 16 mm |
| `pancreatic_cancer` | abdomen | a mass in the head or the body. The duct behind it is wide; with one in the head the bile duct and the gallbladder too | diameter, 12 to 40 mm, and width of the ducts |
| `renal_cyst` | abdomen | one ball of fluid at the rim of a kidney | diameter, 10 to 60 mm |
| `renal_cancer` | abdomen | a mass of one kidney that bulges out and displaces its neighbours, with a necrotic centre when large | diameter, 16 to 76 mm |
| `hydronephrosis` | abdomen | wide calyces, pelvis and ureter of one side | width; the ureter 6 to 14 mm |
| `polycystic_kidneys` | abdomen | two large kidneys full of cysts | volume, and number and size of the cysts |
| `cancer` [49] | prostate | one ball in the peripheral zone: low T1, T2 and ADC | diameter, 8 to 20 mm |
| `benign_hyperplasia` | prostate | a transition zone that grows by glandular and stromal nodules, flattens the peripheral zone and lifts the floor of the bladder | volume of the zone, nodules, middle lobe |
| `fibroid` | female_pelvis | a dark ball in, under or on the wall of the uterus (`record["seat"]`) | diameter, 12 to 70 mm |
| `ovarian_cyst` | female_pelvis | a ball of fluid of one ovary, whose rest lies at its rim | diameter, 26 to 80 mm |
| `endometrial_cancer` | female_pelvis | a mass that fills the cavity and grows into the wall | size and `record["wall_share"]` |
| `breast_cancer` [51] | breast | one ball in the gland of one breast: T2 1.48 times that of the gland, T1 the same within the spread, low ADC. No spicules, no enhancement | diameter, 8 to 30 mm |
| `disc_degeneration` [52] | lumbar_spine | the nucleus of 1 to 4 of the lower discs loses T2: Pfirrmann II to III below a severity of 0.5, IV to V from there. The discs keep their height | number of discs, grade |
| `disc_herniation` | lumbar_spine | disc tissue from L4/L5 or L5/S1 in the canal, in place of fat, CSF and roots | length, 3 to 10 mm, and width |
| `cuff_tear` | shoulder | a hole in the supraspinatus tendon filled with fluid, from the joint side; full thickness from 0.5. The tendon does not retract and the muscle keeps its fat | depth and width, 8 to 28 mm |

| `meningioma` | brain | a ball with a broad base on the inside of the skull; it pushes the brain (`midline_shift_mm`) and not the bone. Oedema around it in two of five patients | diameter, 18 to 47 mm (median of 42: 28.5 mm, 10.1002/brb3.2769) |
| `subdural_haematoma` | brain | a crescent of blood over one hemisphere, above the tentorium, of a `stage` as in `haemorrhage`; the brain and the falx move away from it by `midline_shift_mm`, about half the thickness. That is 3.3 mm at 24 ml, 6.7 mm at 94 ml and 8.7 mm at 146 ml; 57 patients had 5.6 +- 4.0 mm at the foramen of Monro and 0.8 mm more for every 10 ml (10.1007/s00062-022-01162-1), so between patients the shift grows here about half as fast. A `severity` below 0.1, which no drawn patient has, goes on to a layer of 2 mm that shifts the midline by 1 mm. The falx moves as one with the brain, and in a real head it bends | thickness, 6 to 19 mm |
| `abscess` | brain | pus with a low ADC (0.63e-3 mm^2/s in 10.1007/s002340050726) in a smooth wall of 2.2 mm, oedema, mass effect with its `midline_shift_mm` | diameter, 16 to 34 mm |
| `metastases` | brain | 3 to 10 balls where white matter meets the cortex, the larger ones in oedema; lesion 0 is on slice 0. No necrosis and no mass effect | number and size |
| `cavernoma` | brain | lobes of old and new blood in a dark ring | diameter, 9 to 22 mm (mean 14.8 mm in 10.4103/2152-7806.157071) |
| `epilepsy_sclerosis` | brain | one hippocampus is small with a long T2 (drawn with its detail), 21 mm below the reference slice | volume lost, up to 60 percent |
| `vertebral_fracture` | lumbar_spine | T12, L1 or L2 has lost height at the front, with a dense line and water in its marrow. The spine above does not bend | height lost, 0.25 to 0.65 |
| `vertebral_metastasis` | lumbar_spine | 1 to 5 bodies with a deposit of low ADC (0.42 of normal marrow, 10.1148/radiol.2253011707) | number and size |
| `modic_change` | lumbar_spine | marrow on both sides of L4/L5 or L5/S1, `stage` `type_1` (water), `type_2` (fat) or `type_3` (dense bone) | height, 4 to 13 mm |
| `spinal_stenosis` | lumbar_spine | thick ligament around the sac at L3/L4 or L4/L5; the roots in it are covered | width of the sac, 0.7 to 0.25 of its depth |
| `thyroid_nodule` | neck | 1 to 3 nodules, the first one with fluid in more than half of the patients | diameter, 7 to 22 mm |
| `lymph_node` | neck | 2 to 6 large nodes behind the vessels, most on one side | short axis, 11 to 19 mm |
| `cord_lesion` | neck | one long lesion in a side of the cord | length, 13 to 40 mm |
| `avascular_necrosis` | hip | dead bone at the top of one head inside a dark line; oedema down to the neck above a severity of 0.5 | width, 21 to 44 mm |
| `osteoarthritis` | hip, knee | thin degenerated cartilage, cysts, spurs and fluid. Fluid takes the place of lost cartilage, so the joint space keeps its width | all of them |
| `labral_tear` | hip, shoulder | a cleft of fluid in the upper labrum | its length |
| `marrow_oedema` | knee | water in the marrow of the femur or the tibia under the joint | width, 16 to 34 mm |
| `effusion` | knee | fluid in the pouch above the kneecap | its size |

`hydrocephalus` and `spondylolisthesis`, dementia, two cardiomyopathies and tears of a ligament and of the meniscus are in
[patient-structure.md](patient-structure.md#diseases-of-shape), with aneurysm and plaque. Those of the chest and the aorta are in [patient-chest.md](patient-chest.md).

`severity` acts on every pathology of the table and is refused for `healthy`; `hours` (acute stroke,
0 to 9) and `territory` act on stroke only. `hours` without `stage` is refused when the seed draws
another stage than acute, so give `stage="acute"` with it. A slice that misses the lesion has an
empty mask.

Refused by name: an unknown anatomy, pathology, stage or territory; a pathology on the wrong
anatomy; `stage`, `hours` or `territory` on a disease that has none; `contrast_agent` without `tumour`, `meningioma`, `abscess` or `metastases`; a field
strength with no cited values; a pixel above 0.7 mm for `cartilage_damage` and the tears of the knee, or above 2 mm for
`multiple_sclerosis`, 3.2 mm for `cancer` and `breast_cancer`, 3.6 mm for `infarct`, 2.5 mm for `disc_degeneration`, or 1.5 mm for
`disc_herniation` and `cuff_tear`. The later diseases: 2 mm for those of the brain that are not masses, of the spine and the neck, 1.5 mm for `spinal_stenosis`,
`avascular_necrosis`, `marrow_oedema`, `effusion` and a `labral_tear` of the shoulder, 1.6 mm for `cord_lesion`, 1 mm for `osteoarthritis` and 0.8 mm for a
`labral_tear` of the hip.

Tissue values of the lesions from `meningioma` on are assumptions but for these, each a ratio to the healthy tissue of the same study: all four of a meningioma, the ADC of pus, of solid metastases, of
vertebral metastases and fractures, and the T2 of oedema in bone (10.3390/diagnostics15131634). So are perfusion, uptake and kurtosis (`late_lesions.LESIONS`).
With `contrast_agent` the meningioma, the wall of the abscess and the metastases take up what the rim of a tumour does, 1.5 1/s.

The diseases of the abdomen from `liver_metastases` on, `benign_hyperplasia` and those of the female pelvis are bodies in 3-D of a
[true shape](#an-abdomen-and-a-pelvis-of-true-shape-true_shape). They may lie anywhere in their organ, so use `render_volume`, or `record["centre_mm"]` for a
slice through one; `liver_lesion` and `cancer` stay on the reference slice. A pixel of at most 3.2 mm is needed for `gallstones`, `pancreatic_cancer`,
`benign_hyperplasia` and `endometrial_cancer`. All sizes are assumptions. A metastasis or a cancer has one tissue but for a necrosis in the kidney, no vessel is invaded and nothing spreads.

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
`multiple_sclerosis`, `stroke`, `tumour`, `haemorrhage`, `white_matter_disease` and `dementia` in a brain (not a tumour with a haemorrhage: one patient has one
mass effect), any of the later lesions of a brain with those (one of tumour, haemorrhage, meningioma, subdural haematoma, abscess and metastases, and one of dementia,
hydrocephalus and hippocampal sclerosis), `infarct` with `dilated_cardiomyopathy`, `liver_lesion` with `fatty_liver`, and
`disc_degeneration` with `disc_herniation`. In an abdomen and in a pelvis any go together but these, which are refused by name: `polycystic_kidneys` with
`renal_cyst` or `hydronephrosis`, and `cirrhosis` with `splenomegaly` (it has one) or `fatty_liver`.
Refused by name: a disease given twice, `healthy` with another disease, and a disease of another
anatomy. A pixel must be fine enough for every disease.

**Overlap (assumption).** A cell holds one lesion, so where two overlap the one painted later wins:
`fatty_liver` first, then `multiple_sclerosis`, `stroke`, `tumour`, `liver_lesion`, `disc_degeneration`,
`disc_herniation`. So a focal liver
lesion holds no fat, a stroke replaces MS lesions and a tumour, oedema included, replaces both. A
disease can therefore be partly or wholly hidden. The tumour's mass effect moves the anatomy, not the
other lesions, which show only where their host tissue is afterwards. That is the default.

**Diseases that act on each other (`interaction="combined"`, assumptions).** In a brain
`PatientSpec(..., also=..., interaction="combined")` keeps what the rule above hides:

* the mass effect of the tumour or haemorrhage moves MS lesions and infarcts with the tissue they lie in;
* the enhancing rim and the core replace every lesion under them;
* anywhere else the ratios of T1, T2, PD and ADC of the lesions of a cell multiply, so oedema adds to the T2 of a
  lesion, up to the values of CSF. The cell has the label of the infarct, else of the MS lesion, else of the
  oedema, and `disease_masks` counts it there.

Cells with one lesion keep their bits where the tumour moves nothing. `record["overlap_rule"]` says which rule was used. The
diseases do not change each other's size. `course` takes several with `also`, below. In a `lumbar_spine` the
rule gives a `disc_herniation` the loss of T2 of its `disc_degeneration`, if both are of one disc (assumption). A `liver_lesion` in a `fatty_liver` needs no rule: it holds no fat. Rules are the rows of
`disease_interaction.INTERACTIONS`; an unknown one, one disease alone and another anatomy are refused. So are diseases on which the rule has no effect: in a
brain fewer than two with lesions (`dementia` and `hydrocephalus` have none), in a `lumbar_spine` any without both `disc_herniation` and `disc_degeneration`. Without `interaction` they are drawn.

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
* `course`: give every disease of the maps, the first as `kind` and the others in `also`; fewer are refused.
* `tumour_growth.with_tumour`: **refused**, since it rewrites the one lesion of the
  maps and would lose the others. Growth densities (`grow_tumour`) can be computed but not applied.

## Breathing and the heartbeat (`patient_motion`)

`render_patient(..., phase=(breath, beat))` deforms a heart, an abdomen, a prostate or a pregnancy (`fetus`); the drawn tissue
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
scanner. `flow(phase)`, if given, returns the `VolumeFlow` of the layers of a phase, with the heartbeat of `physiology`:
`flow=lambda phase: vessel_flow(render(phase), heartbeat=beat)`, best made once for each phase.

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
  Between the two parts a heart is not at end-diastole: at 0.7 of a regular beat, where many scans have their gate, its contraction is
  0.26 with the default rates. `Physiology.reference()` gives the state that a gated scan sees, so render the image that it is compared
  with at that phase. With `Filling(0.25, 0.0)`, the curve of one wave, the heart is full there.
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
`blood_outflow` draws scales with it, and a speed the caller gives stays as given. So do the speeds that
`vessel_velocity` and `vessel_flow` take from `VESSELS`, but for
the vessels of the brain, which holds its own flow (ASSUMPTION for a moderately weak heart; at an ejection fraction of at most
35 % it was 19 % less than in health, doi:10.1016/j.amjcard.2005.11.059); `record["speeds_autoregulated"]` names them. The velocity of `BloodFlow` and of a `VelocityField` you fill yourself is
the caller's: multiply it by `stroke_share`, and by `HeartState.stroke` for one beat. That mean speed goes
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
  `cine_navigator.navigated(physiology, Navigator(window=0.2), scan_s)` returns the physiology of a scan that reads only after R waves at which the breath is
  out, and its efficiency; window and error are assumptions, and the time and saturation of the navigator are left out.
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
seen in, and gets no phase from its velocity.

**Muscle that moves through the slice (`wall_history=True`).** The ventricle shortens, so muscle that has not seen the pulses comes into the slice and is brighter.
By default the wall is as at rest. With the option, myocardium, infarct and its oedema are followed as the blood is, each with its own relaxation times, and
`record["wall_gain"]` is the mean signal of the wall in every frame over that at rest. It goes with `inflow` or without it. Assumptions: the apex is at rest, every height over it
shrinks as the ventricle does (12 % in health) while the section of the wall grows by as much, a column of the wall is of one tissue, and it goes on above
the base. The rendered ventricle shortens about its centre instead; its shape is not changed, only its signal.

**It overshoots.** Balanced, 3 T, TR 2.9 ms, 8 mm, mean over the off-resonances of a period: end systole is 1.60 times as bright as end diastole at 60 degrees and 1.42
at 23 degrees, from 1.2 to 1.7 by off-resonance; a small set of real breath-hold cines showed 1.30 +- 0.05 at a nominal 60 degrees. What sets it is how far the muscle
goes through the slice. A recursion like the one below, in layers of 0.05 mm, with muscle of 1169 and 44 ms in a slice 56 mm above the apex, where 12 % of shortening is a way of 6.7 mm, has 1.48 as the mean over 16
off-resonances of a period; 9, 6 and 3 % of shortening give 1.40, 1.30 and 1.18, and slices 45, 30 and 15 mm above the apex 1.44, 1.35 and 1.24. So 1.30 is what a way of about 3.4 mm gives.
The rest does less: 0.7 of the flip angle gives 1.43, slice edges 0.4 and 0.8 mm soft 1.60 and 1.49, both 1.42, a T1 of 800 ms 1.42. The way follows from the form of the model, an apex at rest and
shortening that is even along the ventricle. Whether that is too far for the slices of those cines is not known: their height and motion were not measured, and no
published way at mid-ventricle was found to compare with. It is off by default for that reason, and nothing was fitted to the measured value. One over the length
of the ventricle is linear in its contraction, as the renderer has it. A plain recursion with the same shortening, layers of 0.016 mm and the pulses of the scan gives the gain
of every frame within 2.2 % at 60 degrees and 1.4 % at 23 degrees (3 T; 0, 57.5 and 115 Hz). With a length linear in the contraction instead, end systole
over the first two of 25 frames at 60 degrees and 115 Hz is 1.61, not 1.49: the brightening depends on how the ventricle shortens, not on its shortest length alone.
`history_error` stays the estimate for a scan without the option.

Blood is spoiled as the file says: the phase cycle of its pulses and its gradients along the slice, at the time that the file plays
them, turn what is left of each parcel between two pulses, by the phase of the cell it is seen in, which spreads over the cell with the
gradients in the plane. A file read with `ideal_spoiling=True` leaves nothing transverse, and so does a file without a phase cycle that is not balanced.
Such a scan plays every pulse, also of a regular beat, and follows 16 phases, or 64 where the spoiler leaves less than three turns across the slice.
Against particles in motion, a program of its own (TR 8 and 10 ms, flip 12 to 20 degrees, 6 to 15 mm, one patient, with breathing or irregular beats too), the gain is 0.3 to 0.9 % off
(rms), what the blood adds to k-space 2 to 3 % and all of k-space 0.4 to 1 %. With the spoiler along the readout, 2.6 to 4 cycles per pixel, these are 0.2 to 0.5 %, 5 to 9 % and 1.4 to 2.2 %.
The gain is that of the first coherence. A spoiler of no whole number of turns across the slice leaves a second one that the samples see: k-space is then 3.0 % off
at 2.5 turns, 2.3 at 3.5, 1.8 at 4.5 and 1.6 at 5.5. Where the second has more than 0.15 of the signal of the first, as with 1.5 turns, or with about a cycle per pixel or less
along the readout alone, the sequence is refused by name.
On a V100, 200 frames, 36 states and 8 coils take 0.3 s without inflow and 1.9 s with it at 128, 0.6 and 2.7 s at 192 (9 and 13 ms per
frame), with 1.5 and 3.8 GiB instead of 0.45 and 1.2; ideally spoiled 0.8 and 0.9 s. The blood is played once for each of about 30 modes of its gain, and in
each coherence that the samples see. With maps of B0 and B1, where every cell is a kind of matter, it is 3.1 and 4.9 s at 128, 6.7 and 9.5 s at 192, in 1.6 and 4.0 GiB.

With eddy currents the blood takes the mean repetition, not each. Refused by name: `start_up`, a heart that does not beat, a patient without `HeartFunction`, and a balanced sequence with a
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
cells. Not in these factors: the history that earlier repetitions leave in moving
transverse magnetisation (so balanced and fast spin echo are approximations) and a preparation pulse before a
gradient echo (refused); [`physics=SpinPhysics(flow=FlowHistory())`](spin-physics.md#blood-and-motion) follows both. Not modelled: vessels in plane beyond one direction (see the velocity per cell below),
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
over `(1 - narrowing)^2`. The lumen itself is not narrowed. The blood of the chambers does not follow the volume of a
`HeartFunction`: between the two fillings, while that stands still, it moves at up to 50 cm/s. Not modelled: wall motion, transport of
spins between cells from one excitation to the next, acceleration. A patient who moves: see below.

### Fluid that pulsates (`csf_flow`)

`csf_velocity(maps)` is a `VelocityField` for the cerebrospinal fluid of an axial slice of a brain, for `play` and
`acquire_phase_contrast`; `blood=vessel_velocity(maps)` puts it beside moving blood. The fluid goes down in systole and up in diastole
as one sinusoid per beat, and what goes returns. `add_aqueduct(maps)` paints the aqueduct, which the patient lacks, in a slice
between -32 and -12 mm (`render_volume(..., offset=-10)` with slices of 2 mm); its 1.9 mm need cells below 0.95 mm.

```python
maps = add_aqueduct(render_volume(spec, matrix=256, fov_mm=154, slices=1, slice_mm=2.0, offset=-10, field_t=3.0)[0])
maps = replace(maps, flow=csf_velocity(maps, heartbeat=Heartbeat(870.0)))
cine = acquire_phase_contrast(maps, scanner, matrix=(256, 256), venc_cm_s=12, tr_ms=30, te_ms=12, flip_deg=10, noise_seed=1)
```

| Place | Volume to and fro, mm^3 | Caudal peak after that of arterial flow | Status |
| --- | --- | --- | --- |
| Aqueduct | 43 | 52.5 degrees of the beat | **source** |
| Ventricles above it | 43 at -12 mm, falling to 0 at 21 mm | as the aqueduct | **assumption** |
| Around the brain | 615 at the foramen magnum (-75 mm), falling to 0 at the vertex | 5.1 degrees at the neck, 22.1 from -30 mm up | ends **source**, course **assumption** |

The volumes are those of 36 healthy adults (10.1186/s12987-024-00520-0), the lags those of Wagshul et al. 2006
(10.3171/jns.2006.104.5.810, abstract read; that its negative lag means later is our reading), the diameter that of 10.1002/jmri.70139. The
speed follows from the volume and the area of the slice: 5.2 cm/s on average in the aqueduct at the peak, where 5.0 up and 5.6
down were measured, and below 0.1 cm/s around the brain. `CsfPulse(net_ml_min=-0.47)` adds the small net flow that was measured in the
aqueduct; the default is 0. Laminar flow in the aqueduct is an assumption (the pulsation flattens it), as is its place.
`csf_slab(layers)` (`csf_slab`) gives a slab this motion, a `VolumeFlow` for a volume scan, without blood or inflow. A played scan of this slow fluid also shows a small velocity where nothing moves, the rest of its transverse magnetisation: subtract a scan of the fluid at rest. `add_fourth_ventricle(maps)` paints a fourth
ventricle of 1.8 mL between -58 and -32 mm, which passes the volume of the aqueduct on evenly to its outlets (assumptions).
`csf_velocity(maps, breath=CsfBreath(phase=0.25))` adds the speed at one phase of the breath, 0.53 of the cardiac peak in the ventricles and 0.38 around the
brain, from the means of 10.1186/s12987-017-0074-1 for breaths of 6 s; that CSF rises in inspiration is an assumption, and the
phase holds for the whole scan.
Left out: velocity in the plane, the jets at the foramina of Monro, and the higher
harmonics of the beat, so the real downstroke is shorter and faster.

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
liver.

Blood may turn round: `Vessel(systolic, diastolic, direction, "triphasic", reversal_cm_s)` runs back between
end-systole and the share 0.6 of the beat, a negative diastolic speed all through diastole. Its history is then
followed back and forth along its streamline: a pulse that finds it in the slab saturates it, and it recovers
between all pulses, also outside, so blood that comes back by either face keeps what is left of its
saturation. No vessel of the table reverses by default. Checked against spins walked back one by one, 6000
pulses long, for four waveforms and two speeds: within 1 percent per layer.

A measured waveform of one's own is `Vessel(systolic, diastolic, direction, "wave", wave=(...))`: values at equal steps from the
R wave on over one beat, straight in between, as shares of the way from the diastolic speed (0) to the systolic one (1, the largest;
below 0 is slower than in diastole, and may turn round). It works in slices, slabs, nets and moving walls, and the record holds it.

In an irregular rhythm (`Heartbeat.beats_ms`) each readout has the speed of its own beat, and its blood the way it went
over the real beats, before which every beat was regular. The blood that passes a vessel in systole is the stroke of
the beat times that of a regular one, in every vessel, that of the brain too: the speed in systole is scaled with the stroke over
the ratio of the lengths of systole, in diastole with the stroke alone (`beat_ways.paces`). The paper behind the stroke (Ko 2005)
measured the peak VELOCITY; as the volume follows its law here, the peak after a short interval, whose systole is
shorter, is higher than the paper's by that ratio (1.07 instead of 0.85 of a regular beat after 560 ms at 850 ms).

Two limits. In beats that are not gated, blood has one enhancement for each frame of the beat, that of the middle of the frame: with 8 frames 6 to 13 %
rms per cell against the true time of each readout; more `frames` lower it. And flow that reverses in a steep vessel
(60 degrees off z) is followed with 1.4 to 2.9 % rms per cell, its mean within 0.2 %. An ideally gated cine (`acquire_phase_contrast`, `acquire_volume_phase_contrast`) has no single
beat to show and refuses such a rhythm; a volume over real beats takes it with `views`.

Refused: tubes that meet, a path of which some blood leaves the slab and comes
back, and a painted vessel of fewer than 2 cells per diameter (the root of the cells of a section times
4 / pi; render a finer matrix or several thin layers to a partition). Not modelled: the longer way
round the outside of a bend, secondary flow (`swirl=` below adds a helical part of a chosen size).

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

### Vessels that branch and join (`vessel_net`, `net_volume`, `vessel_anatomy`)

```python
from spectramr_io.vessel_anatomy import add_aortic_branches, add_circle_of_willis

layers = add_circle_of_willis(brain, seed=7)  # or add_aortic_branches(abdomen, seed=7)
flow = vessel_flow(layers, frames=8, heartbeat=Heartbeat(900.0))
flow.record["nets"]["circle_of_willis"]["carries"]  # flow of every artery over that of the reference
flow.record["nets"]["circle_of_willis"]["systolic_cm_s"]  # peak speed on the axis of every artery
```

A `VesselNet` is a set of `Path`s. A path that begins or ends inside another one joins it there; the other ends
are free, and take in or let out given shares, or shares by area. Loops are allowed. The lumen is the smooth
union of the tubes, so that the crotch of a fork is rounded (`fillet`), and a stenosis among `jets` narrows it
truly. The velocity is that of a pressure with `k = R^2 - r^2` as mobility: Poiseuille's parabola in a straight tube, and
in a loop the division by `L / R^4`. Not modelled there: inertia, so no separation or helical flow behind a fork. It is
solved for the flux through each face of the grid, over the whole net, also outside the slab; blood is followed through these
faces cell by cell. The speed of the table is that on the axis of the first part with a free start. `paint_nets` paints nets of your own; a slice through
one shows the layer that the slab would.

One waveform holds for the whole net, unless `VesselNet(waves={end: Vessel(...)})` gives free ends one of their own. Only
its shape counts, `outflow` stays the share of the mean flow, and the ends without one take what the others leave, so that the flow
adds up at every fork in every frame. The velocity is then `sum_g p_g(t) u_g(x)` over the groups of ends with one waveform. Each cell keeps the direction
of its mean flow, and cells whose shares agree within 1 / 16 have one waveform; `record["nets"][name]["waves"]` has their number
and `rms_left_out`, the root mean square velocity that this leaves out in the worst frame over that of the mean flow (0.06 for the
aorta: at the forks). Blood may turn round in one branch and not in another.

| Net | From | Assumed |
| --- | --- | --- |
| `circle_of_willis`: two internal carotids, basilar, middle, anterior and posterior cerebral, three communicating arteries | diameters (867 people; the middle cerebral from CT angiography), shares of the flow, carotid flow and its waveform | the course of each artery |
| `aorta`: with coeliac, mesenteric, renal and common iliac arteries, in place of the drawn aorta | diameters of coeliac, mesenteric and iliac arteries, angle of the fork, length of the aorta, resistive indices | the course of the side arteries, the 5.5 mm of the renal ones, the shares of the flow (those of a published model of the circulation) |
| `carotid_left`, `carotid_right`: `add_carotid_bifurcations(neck, seed=7)`, in place of the drawn arteries; `carotid_net` alone (`common_carotid`) for layers of your own | diameters, their ratios, both angles, shares | no bulb; in the neck the plane of the fork, the internal branch behind the external one |

The shares of the circle of Willis, too, are constant over the beat: carotids and basilar pulse alike, so that no
communicating artery turns round between systole and diastole.

The flows in the brain are near the measured ones, the speeds are too high. One waveform and Poiseuille's parabola, whose axis runs at twice the
mean, fix the speed of every branch by its share of the flow and its calibre (means, systolic, on the axis):

| Artery | Net: flow, speed | Measured |
| --- | --- | --- |
| middle cerebral | 169 ml/min, 124 cm/s | 21 % of 717 ml/min; 73 to 75 cm/s in 4-D flow at 3 T, 77 to 83 in Doppler (doi:10.3390/diagnostics12010023) |
| aorta at the start of the net | 2.6 l/min, 100 cm/s | 2.3 +- 0.4 l/min (doi:10.1016/S0021-9150(03)00099-6), 102 cm/s |
| aorta below the kidneys | 0.51 l/min | 0.9 +- 0.3 l/min |
| renal | 450 ml/min, 141 cm/s | 413 +- 122 ml/min (doi:10.1186/s12968-014-0105-x), 365 to 717 (doi:10.1007/s10334-019-00772-0) per kidney; 85 cm/s (49 to 150; doi:10.1016/S0301-5629(98)00142-2) |
| coeliac | 550 ml/min, 106 cm/s | 100 to 237 cm/s (doi:10.1016/j.jus.2010.09.002) |
| superior mesenteric | 630 ml/min, 124 cm/s | 380 to 640 ml/min, 124 to 218 cm/s (the same) |

Carotids and basilar bring 92 % of the flow to the brain, and the arteries behind them take 82 % (the rest leaves by branches
that are not drawn). The net shares out all of it, so each of these arteries has 12 % more than was measured. The side
arteries of the aorta have flatter waveforms than the aorta, from their resistive indices: 0.71 in the kidneys (ten people,
doi:10.1186/s12968-014-0105-x), and 0.74 and 0.825, the middles of the published ranges, in the coeliac and the mesenteric artery. 

The renal speed, 141 cm/s, is **still above the measured mean of 85 cm/s**, though inside the measured range of 49 to 150. The flow is not the reason: 450 ml/min
is 9 % above the 413 measured. Two assumptions are: the assumed calibre of 5.5 mm, as the speed goes with one over the square of the diameter, and
Poiseuille's parabola, whose axis runs at twice the mean, where a short artery near the aorta has a flatter profile. A `plug` profile would halve
the speed on the axis for the same flow. `seed` spreads the renal speed further, from 106 to 153 cm/s in two draws. What is left
for the legs is too little: the measured flows of the organs add to more than the measured loss of the aorta.

`seed` draws the calibres, angles and lengths with their published spread, cut at 1.5 standard deviations; without it
they are the means. The papers are named in `vessel_anatomy`. A communicating artery too thin for the cells is left out and
named in `record["vessel_nets_left_out"]`, as in people who lack one; any other part needs a diameter of `sqrt(3)`
cells along every axis, or the net is refused. `vessel_anatomy.COARSEST_MM` names the longest cell side and thickest layer that
serve every seed: 0.86 mm for the circle of Willis, 2.65 mm for the aorta, 2.03 mm for the carotid bifurcation; `coarsest_mm(name, jets=)`
with a stenosis. Also refused: a net
whose blood leaves the slab and comes back. Below the fork of the aorta the drawn vena cava ends too. The thoracic aorta, the arteries of the lungs and their diseases are in [patient-chest.md](patient-chest.md);
what they brought serves every net: `Path(scale=)` tapers a vessel, `VesselNet(pulse=PulseWave(speed, rr_ms))` lets the beat arrive later along it, `VesselNet(waves=, reservoir=(part, ...))` lets walls store blood over the beat, and `VesselNet(flaps=(Flap(...),))` parts it by a flap. The kidneys
follow the breath, the ends of the renal arteries do not.

| Checked | |
| --- | --- |
| what enters a cell leaves it; the shares below a fork; both daughters against the parent, 5 phases | to 1e-7; 1e-6; 1e-5 |
| the seven nodes of the circle of Willis, for three divisions of the inflow | to 1e-6 |
| its communicating arteries against a network of resistances | within 1 % of the largest |
| parabola in a tube leaning by 0 and 40 degrees, rms of the axis speed (`plug`, leaning) | 0.03 (0.12) |
| the way of the blood through a fork against points walked in small steps | within 0.5 % |

`vessel_flow` of the aorta and the arteries of the lungs in a chest of 168 x 168 x 121 costs 0.16 s on a P100 and 0.5 s on 2 CPU cores, once
for a patient; the scan costs what its cells cost. The waveforms of the branches add 0.7 s for the aorta in 48 layers on 7 CPU cores.

### Blood that turns about its vessel (`vessel_swirl`)

`vessel_flow(layers, swirl=Swirl("aorta", 0.3))` adds the speed `c (r / R) v_s(r)` round the axis of one vessel without branches, `v_s` the speed
along it; `share` is the largest of it over the speed on the axis, positive for a right-handed screw along the flow. It does not depend
on the angle, so it has no divergence, and the volume flow stays. Its size and form are **assumptions**, no pressure drives it, and the inflow is
that of the straight flow: blood turns in its own layer. In a vessel that the anatomy draws, the axis is the middle of its
cells in each layer. Refused for a net. Without `swirl` nothing changes.

### A flow field of your own (`flow_import`)

```python
from spectramr_io.flow_import import FlowField, acquire_imported, place_flow

given = FlowField(velocity_cm_s, spacing_mm=(1.0, 1.0, 1.0), first_mm=(-20.0, -20.0, -40.0), shift_mm=(9.0, 18.0, 0.0))
layers, flow = place_flow(layers, given, frames=16, heartbeat=Heartbeat(900.0))
flow.record["divergence"]                       # {"given": {...}, "resampled": {...}}
data = acquire_imported(layers, scanner, flow, noise_seed=1, matrix=(16, 64, 64), slab_mm=48.0, venc_cm_s=150.0, ...)
maps = replace(layers[5], flow=flow.slice(layers[5], 5))   # one slice, for play
```

`velocity_cm_s` `(T, 3, nz, ny, nx)` is a velocity from a simulation or a 4-D flow scan at `T` even steps over a beat; `lumen` says where the
vessel is (default: where anything moves), `rotation` and `shift_mm` where the grid lies in the patient. The lumen is painted as blood, the field
resampled (trilinear among voxels of the lumen, linear in time, periodic). Nothing makes it free of divergence: the record
reports `rms_per_s`, the root mean square of `div v`, and `relative`, that times the voxel over the root mean square speed, before and
after resampling. A wrong unit or a mirrored axis shows there. For the inflow the blood of each cell is followed back through the
changing field to the face of the slab, over 4 beats at most; blood that did not enter in that time is in the steady state (`steady_share`).

`acquire_imported` runs the phases one by one as an ideally gated scan. Not served: beats that differ, `views`, walls that move,
turbulence inside a voxel. `slice(...)` has the inflow of every `VelocityField`, by the speed through the slice at that moment. No fluid
solver is part of the library.

| Checked | |
| --- | --- |
| Poiseuille's flow through 8 mm at 1.5 mm voxels | volume flow within 4 %, time since the inflow within 2 % |
| a speed that follows a cosine, against its closed form | within 0.25 mm of the way |
| the enhancement of the blood against the same tube as a `Path` | within 5 % |
| divergence of a known field | to 1e-9 |

### Turbulence behind a stenosis (`turbulence`)

```python
from spectramr_io.turbulence import Turbulence

flow = vessel_flow(layers, jet=Jet("aorta", 0.5, centre_mm=20.0), turbulence=Turbulence())
flow.spread_cm_s(frame)               # standard deviation of the velocity in each cell, along every axis
flow.record["pressure_drop_mmhg"]     # {"aorta": [drop over the throat in every frame]}
```

Behind the throat the velocity in a cell spreads: Gaussian, alike along the three axes, with the standard deviation
`sigma`. The mean velocity and the mean phase stay; of the signal is left

`exp(-(2 pi)^2 sigma^2 |M|^2 / 2)`, `M = int g(t) t dt` in cycles s / m from the excitation to the sample,

with the moment of every sample, that of the readout included. An encoding of `venc` differs by `1 / (2 venc)`, so a
spread of `venc / pi` leaves 61 % of the encoded signal. The spread is the same in the jet and in the slow blood beside it; it is
zero before the throat, highest 4 diameters behind it and cut at 14, and follows the speed of the beat, from a
Reynolds number of 400 on. `intensity` is its root mean square over six diameters, 0.13 of the mean speed in the throat.
`PhaseContrast.spread_cm_s` is the truth in the voxels. The pressure drop is `rho / 2 (v2^2 - v1^2)` with the speeds on the axis.

It works in slabs and in slices of vessels along a path or of nets (the `jets` of a net, whose lumen is truly narrow). A slice
through a drawn disc is at the throat and is refused. ASSUMPTIONS: the course of `sigma` between the
measured values, one share for all narrowings, no change within an encoding. In a net the wake goes
on into the vessels that the blood runs into, by the way along their axes from the throat, counted in diameters of
the narrowed vessel; one that only joins the flow has it from the joint on.

On a P100 it adds 0.03 s to the 0.35 s of a scan of 96 x 96 x 16 with 4 encodings and 8 phases, and 9 MiB.

| Checked | |
| --- | --- |
| the loss in `scan_volume` and `play_volume` against 343 spins to a cell, each with a velocity of its own | 1.5e-4 of the signal |
| what turbulence changes over a beat, `scan_volume` against `play_volume` | 2e-5 of the change |
| the loss in the image of a slice against the formula (0.65 left) | within 0.02 |
| turbulent energy behind a throat of 75 % at 10 and 20 ml/s against doi:10.1002/mrm.25698 | +4 %, -9 % |

### Walls that move with the beat (`vessel_wall`)

`vessel_flow(layers, heartbeat=..., walls=Walls())` widens the arteries by a published strain of the diameter:
6.2 % for the abdominal aorta, 7.3 % for the common carotid, 1.3 % for the middle cerebral arteries (area +2.58 % at 7 T,
doi:10.1159/000446397) and 2.1 % for the other arteries of the brain (volume +4.20 % in 4-D CT, doi:10.1161/STROKEAHA.111.626846).
The end of the internal carotid moves far more in phase contrast (area by 0.31 of its mean at 3 T, 0.21 at 7 T); that is not used.
`Walls({"aorta": 0.04})` sets it by vessel or net, and `Walls(seed=7)` draws it within the spread between the people of those
studies: log-normal in the area, with their mean and standard deviation, and cut 2.5 standard deviations above the median
(ASSUMPTION; at most 17 % of the area of a middle cerebral artery, 13 % of the others of the brain, 34 % of a carotid);
the aorta uniform between its age groups. The drawn lumen is the diastolic one; it is
widest at 0.3 of the beat.

The object grid stays. The blood that an artery takes up is a share of the cells around it, ring by ring, and their tissue
keeps the rest, so that the volume of blood is exact for any cell size. The profile is stretched over the wider
lumen. Along the vessel the volume flow falls by what the wall takes up: early in systole the abdominal
aorta stores at most 9.5 ml/s over 5 cm (strain 6.2 %, beats of 900 ms; 12 at 700 ms), 0.15 of a beat after the R wave.
The waveform keeps its volume flow in the middle layer of a single vessel, and in a net
where the blood enters the slab. Blood keeps its place between axis and wall, and its inflow history follows the moving wall and the blood
that it stores. The inflow of the blood in the rings is right as a sum, within 0.5 %. A single ring cell can be wrong
by 0.2 of a mean lumen cell (strain 6.2 %), so ring cells are no truth for inflow.

`record["velocity_field"]["walls"]` has the strains and the area of each lumen in every phase. With walls the truth of a
phase-contrast cine is that of each phase: `blood_fraction`, `vessel_mask` and `magnitude` get a phase axis in front, and
`velocity_cm_s` and `spread_cm_s` are means over the widened lumen. Without walls they keep their shapes.
`volume_flow_ml_s` `(phase, vessel, partition)`, given for every volume, is the blood that crosses each partition.
It works in slabs, and `vessel_velocity` of a slice
has no such option. With `beats_ms` the wall follows the systole and diastole of each real beat, and widens in proportion to
its stroke. ASSUMPTIONS: the curve over the beat, its size in a weak or strong beat, veins and
heart chambers without strain, tissue that gives way instead of moving aside.

| Checked | |
| --- | --- |
| volume of blood in each phase, strains of 2 to 30 %, drawn, painted and net vessels | to 1e-9 |
| fall of the volume flow along the vessel against the growth of the lumen | within 6 % of the largest |
| inflow history against points carried along a widening tube that stores blood, strain 20 %, pulse and triphasic | 0.7 % rms, 3.3 % at most, mean within 0.2 % (without the stored blood 4.8 and 8.6 % rms) |
| the same history in beats of 520 to 1300 ms with strokes of 0.5 to 1.2 | 0.7 % rms, 2.1 % at most |
| the scan against that of a lumen drawn wider by 20 %, change of the image | 0.96 alike, 8 % smaller |
| truth of each phase against the scan, strain 20 %: change of the image at low spatial frequencies | 0.998 alike, size 1.01 |
| volume flow of the truth against that read from the phase of the scan | within 0.01 ml/s of 46 to 184 |
| what the walls change over a beat, `scan_volume` against `play_volume` | within 1e-3 of the change |

A phase-contrast cine of 96 x 96 x 16 with 4 encodings and 8 phases takes 0.61 s with moving walls instead of 0.34 s on
a P100: the blood in the rings is a second sum.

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
follows from the moments of the gradients as written, as on a scanner; `data.velocity_cm_s` is the mean over the lumen of each voxel at the
excitation, unwrapped; `vessel_mask`, `blood_fraction`, `magnitude` (proton density), `record` and `noise_std`, the
noise level of every line `(phase, encoding, ny)`, come with it.
With a `heartbeat` each frame is one heart phase of an ideally gated cine (no variation within a
phase); without it there is one phase. Eddy currents and concomitant fields of the scanner leave
their background phase in the data; `reconstruct_velocity(..., background_order=, static=)` fits and
removes it with `pc_background`, `unwrap=True` runs `pc_unwrap`. `ideal_spoiling=True` takes what is transverse at each
excitation of a slice as gone, as the closed form of a slab does: the signal of Ernst within 0.2 %. Eddy currents and gradient delays change the first moment as well,
so velocities decode by a share too low or too high, about the amplitude of a slow eddy current, which no background
fit removes. Concomitant fields give blood the phase of its place, not of its motion (ASSUMPTION): at 100 cm/s and
within 10 cm of the centre that leaves out at most 0.7 cm/s at 0.55 T and 6 cm/s at 64 mT (rms 0.2 and 1.5). Gradients that
bend over the field of view (`gradient_nonlinearity`) are refused with flow. `record["order"]` is
`segmented`: each encoding is a scan of its own, with the eddy currents of its own lines. `record["velocity_frame"]` is
`patient_at_rest`: with `ScannerErrors(motion=)` the truth, velocities included, stays at the places and along the axes of
the maps, and does not turn with the patient.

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

The truth is the velocity at the place where the blood is **in the middle of the velocity encoding**, some 1.7 ms after the
excitation (`record["velocity_at_s"]`). About that moment a constant acceleration adds nothing to the phase that is decoded. The
image shows blood where it is when its place is encoded: along the readout it is displaced from there by `v_x` times the time
left to the echo, along the phase and partition directions by the velocity times 1 to 1.5 ms. A comparison voxel by voxel at the
wall of a vessel in the plane sees this displacement, and so does one in a jet.

**Jets read too fast, on a scanner too.** Behind a narrow valve blood slows down on its way, and it is seen further on than where its
velocity was encoded. In a jet of 3.5 m/s that widens over 80 mm, at a TE of 5 ms, particles that follow their streamlines read
12 to 18 % above the truth in the 98th percentile of the speed; the scan agrees with them within 2 % (`tests/test_flow_slows_down.py`).
In the ascending aorta with `valve_stenosis` it is 2 % at a severity of 0.5 and 7 % at 1, and single cells at the edge of the jet
read up to three times their speed. A shorter TE makes it less. What remains of the acceleration, and the inflow history, are
those of blood on a straight line from the place of the cell.

**A slice keeps the velocity at the excitation** (`acquire_phase_contrast`): a jet in its plane reads too fast, as slabs did. Blood that
crosses the slice is chosen at the excitation, and one layer does not hold the velocity it has later; scan a slab for a jet.

Every heart phase is a whole scan at one phase of the beat; the slab is excited every TR through the beat,
and the history of the blood follows the beat. With `views` the scan runs over real beats instead (`gated_volume`):

```python
beat = Heartbeat(900.0, beats_ms=(...))   # the RR intervals, at least one for each segment of lines
flow = vessel_flow(layers, frames=8, heartbeat=beat)
data = acquire_volume_phase_contrast(layers, scanner, flow=flow, views=6, ...)
data.record["scan_s"]                     # how long it took
```

Between two R waves `views` lines, each with all its encodings, are read over and over; every phase then takes the readout
of each line that is nearest to its middle (`cine.retrospective_plan`). So the lines of a phase come from many beats,
each with its own stroke, systole and inflow history, and two phases of a short beat may share a readout with its noise; `data.readouts` `(phase, nz, ny)` numbers them. A
heartbeat without `beats_ms` works too. `sampling` must then be one pattern `(nz, ny)`, and lines that are left out
make the scan shorter. The truth of a phase is the flow at the mean speed on the axes, the mean area and the mean
growth of its readouts, over all lines alike; the image weighs the beats of the central lines more, as a real one does. `ScannerErrors(motion=)`
counts the excitations of the file, not the time of these beats. Not modelled: gating by the breath.

| Checked | |
| --- | --- |
| each line of a plug along z in beats of 560 to 1250 ms against its own speed, worked out line by line | 1.3e-5 of what flow adds (the speed of a regular beat: 0.48 off) |
| equal beats against the ideally gated scan, fixed and moving walls | 2e-6 of what a phase changes; equal to the bit without `beats_ms` |
| histories of many beats at once against one by one, also with walls and reversal | 1e-6 |
| volume flow of the truth against the mean over the readouts, strain 15 % | within 0.1 % |

The histories and the sums of all beats are taken together: 48 x 48 x 8 voxels over 64 beats take 1 s on a CPU, as
long as the ideally gated scan. Motion, concomitant fields and gradient errors are summed line by line, each line with
its own beat, in the time of the ideally gated scan with them (4.7 s). Between moving walls every pulse of the history is
followed, which costs more: 10.7 s in place of 6.7 s with motion. In `method="played"` the states are played one after the other.

Plug flow of 80 cm/s at an angle to the axes, no noise, 32 x 32 x 8 voxels: the decoded velocity is within
0.1 cm/s (rms per axis) of the truth inside the lumen when only the blood gives signal. The ringing of the
tissue around adds up to 1 cm/s for a vessel through the slab and 3.5 cm/s for one that crosses the scalp.
At the wall, a voxel weighs its velocities by their signal, so it differs from the mean that is the truth.

The closed form takes the moving cells in tiles of 12 voxels and fits all lines and samples to the few
that span them (`flow_sum`). How many follows from the tile, the moments and the speeds of the scan; a fit
that leaves more than 3e-7 on cells it was not made on is replaced by every line or sample. It holds for the
whole range of off-resonance, T2, T2' and field spread of the blood, and those cells are taken evenly in the value of
each, so that a few cells far from the others count too. Against sums
in double precision, up to 5 m/s, a `venc_cm_s` of 5, an echo time of 20 ms and 256 x 256 lines and
samples, the signal of the blood is within 7e-7. What the motion changes is a part of that signal and is
within 2e-6 of itself, the limit of single precision: the sum over all cells and lines gives 1.4e-6.

96 x 96 x 16 voxels, 4 encodings, 8 phases, 4 coils take 0.3 s and 0.4 GiB on a P100 (the first scan
2.6 s, which writes and reads the four sequences).

### Eddy currents in the order that is played (`eddy_order`)

An eddy current of a line comes from the gradients before it, and those depend on the order of the scan.
`acquire_volume_phase_contrast(order="segmented")`, the default, plays one encoding after the other;
`order="interleaved"` plays all encodings of a line in turn, the dummy repetitions too. With `views` it is always the latter, along the
readouts of the real beats, so that every heart phase has a background of its own and costs a scan of the tissue of its own.
`record["order"]` names it. The difference is large: at 1 % and 5 ms, tissue at rest 10 cm off the centre along
the encoded axis decodes to 8 cm/s segmented and 13 interleaved at a TR of 10 and a TE of 5 ms, to 9 and 15 at 8 and 4 ms, and to 10
and 18 at 6 and 3 ms. Without eddy currents the order changes nothing. `method="played"` plays each file alone and refuses
eddy currents of an interleaved scan. In a slice, which is always played, an eddy current of 100 ms leaves every line another
moment, so the play keeps more states: where it stops at 4096 of them, raise `min_amplitude`
(1e-3 to 1e-2) or set `ideal_spoiling=True`.

Seconds of one scan of 96 x 96 x 16 voxels, 8 heart phases, 4 encodings and 4 coils on a V100 (the first scan of a program takes
up to 3 s more), at most 1.4 GiB:

| | ideally gated | real beats, `views=6` |
| --- | --- | --- |
| no errors | 0.35 | 1.0 |
| eddy currents | 2.9 (interleaved 3.0) | 9.4 |
| motion of 6 poses (`flow_pose`) | 1.3 | 2.4 |
| motion of 6 poses, moving walls | 2.3 | 11.5 |
| concomitant fields | 3.9 | 6.9 |
| concomitant fields, moving walls | 5.3 | 17.5 |

| Checked | |
| --- | --- |
| k and first moment of a file, of files in turn, and along the readouts of real beats, against sums over microseconds of its gradients | within 1 % of what the errors change |
| every k-space sample of blood of one velocity in a slice, in the closed form in both orders and in the engine, against `exp(-2 pi i M . v)` with `M` of those sums | within 2 % of what the errors change |

### A patient who moves while blood flows (`flow_pose`)

`ScannerErrors(motion=Motion(...))` works with the flow of a slice and of a volume, in `scan_volume`, `play_volume`, `play` and the
phase-contrast scans. In the pose `R r + d` a cell of blood lies there in the scanner and moves with `R v`, so its phase
is `(R^T M) . v` for the moment `M` of every sample; walls, turbulence, irregular beats and the edge of the readout follow, and
the coils and B0 stay with the scanner. In a phase-contrast cine every phase and encoding goes through the same motion. A breath, which moves
organs by different ways, is a volume of its own for each phase (`scan_moving_volume(flow=...)`).

The closed form sums the lines of a pose at once, as of a patient at rest there. A pose costs about the time of 11 lines, so with
fewer than 16 lines a pose, as in a steady drift, each line is summed alone: 17 s instead of 3 s for a cine of 160 x 160 x 32
in 4 heart phases, with 853 lines for each of 4 encodings, on a V100.

ASSUMPTIONS: the inflow history, and the B1 of its pulses, are those of the patient at rest, so the faces where fresh
blood enters move with the patient (with a breath: as if the patient always was in that phase). For a shift along the slab
the enhancement by fresh blood is then off by, rms over 36 mm at TR 8 ms and 12 degrees: at 3 mm 13, 5 and 1 % for 5, 15 and 80
cm/s; at 10 mm 51, 19 and 4 %. A motion between two
excitations gives no velocity phase, neither to blood nor to tissue. `play_volume(method="tissues")`, a bent gradient and a slice profile are refused.

| Checked | |
| --- | --- |
| a quarter turn against the maps and the flow drawn turned, both engines, slice and volume | 2e-6 of what the blood adds |
| 20, -15 and 30 degrees with a shift, against a sum over the blood with the gradients of the file | 9e-6 |
| three poses summed pose by pose against line by line: laminar, turbulence, walls, irregular beats | 2e-6 of what the blood adds |
| `scan_volume` against `play_volume` over several poses: laminar, turbulence, walls, irregular beats | within 5e-5 of what the blood adds; laminar 1e-6 to 1e-5 |

## Gas (`patient_susceptibility`)

`patient_b0(spec, ...)` is the off-resonance in Hz of a slice from the susceptibility of the lungs, the gas
in stomach, colon and rectum, the sinuses and ears of a head that [has them](patient-structure.md#more-of-an-anatomy-patientspecdetails), and the air outside, for `ScannerCondition.b0_hz`: a dipole convolution on a
coarse stack (5 mm), with a polynomial shim in the slice. The field points along the patient, as in a horizontal bore; `b0="y"` is that of an upright field across a patient who lies on the back, `"x"` across from side to side, the axes of
`ScannerCondition.b0_axis`, and `b0=(x, y, z)` any direction in the axes of the slice, which an oblique one needs (a short axis of the heart). It serves every anatomy: the heart between the lungs is tissue, the airway of a neck and the
lungs of the breast and the shoulder count, and the outline of a spine or a neck goes on along its axis. Tissue is -9.4 ppm relative to air and lung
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
When the patient moves, this field goes along: `patient_field.carry_b0` ([what moves with the
patient](scanner-twin.md#what-moves-with-the-patient)). `parts=True` returns the part of the tissue and that of the shim, which stays. When the patient breathes, the
gas moves in the body, and each phase has a field of its own; the scanner was shimmed once, which `shim_phase` says:

```python
rest = patient_b0(spec, **grid)

def render(phase):
    moved = patient_b0(spec, **grid, phase=phase, shim_phase=(0.0, 0.0))
    return carry_b0(render_patient(spec, **grid, phase=phase), moved - rest)
```

for `play_moving`, `scan_moving_volume` and `acquire_cine`, with `rest` in `scanner.b0_hz`. The
blood of a cine with `inflow=True` takes the field of the cell and the state it is seen in. From breath out to breath in the field of the tissue then changes by 5 to 7 Hz in the median cell of a
heart slice and 48 to 56 Hz in one of twenty, against under 1 Hz and 1 to 9 Hz in the abdomen (simulated, three patients
each, 3 T).

Limits: the field is computed on 5 mm cells and interpolated, so the gradient at a gas boundary is smoothed
and the loss there is a lower bound; the slice is taken as a box. Tissue has no T2' of its own unless it is
[given one](#t2-of-the-tissue-tissue_dephasing).

### T2* of the tissue (`tissue_dephasing`)

The maps hold T2, so a gradient echo of a patient decays with T2 and the field it is given: longer than
measured. `with_r2_prime(maps)` gives every tissue its R2' (`TissueMaps.r2_prime`, 1/s by tissue) from the
measured T2*, `R2' = 1/T2* - 1/T2` with the median T2 of the tissue in the maps, at least 0. It is off unless
called, and then the scans are the same to the bit. `play`, `play_volume`, `scan`, `scan_volume`, `acquire_mt`,
`acquire_cest` and `functional_series` take it. A `t2_prime_ms` that is given wins; the two never add. Give
the function all slices of a patient together, before a contrast agent changes their T2.

| Tissue | T2* at 1.5 T, ms | T2* at 3 T, ms | Source |
|---|---|---|---|
| cortex, white matter, deep grey | 89, 72, 59 | 60, 55, 46 | [functional twin](functional-twin.md#published-sizes), 0.5 to 7 T |
| myocardium | 42.7 | 33.3 | 10.1002/jmri.20816, 20 people; others found 32 and 21 (10.1186/s12968-016-0259-9) |
| liver | 25.5 | 14.5 | the same two; the second 26 and 17 |
| kidney, cortex and medulla | 76.7, 60.7 | 52.0, 35.4 | 10.1097/rli.0b013e31828b9830, 17 people |
| lung | 2.11 | 0.74 | 10.1002/mrm.22829, 5 people |
| spleen | 63.5 | - | 10.1016/j.mri.2008.08.004, 7 people |
| muscle | - | 24.4 | 10.1371/journal.pone.0049337, calf of 22 people |
| cartilage | - | 26.7 | 10.1038/s41598-020-72299-7, patella of 18 people |
| prostate, peripheral, transition, cancer | - | 35.9, 46.2, 38.5 | 10.1259/bjr.20210461, 145 patients |
| liver lesion | 42.9 | - | 10.1371/journal.pone.0091751, 79 carcinomas |

Outside the brain a value holds at its fields and between them, not beyond. Tissue without one (fat, marrow,
meniscus, blood, cerebellum, bowel, fluids, and all tissue of the breast, spine, neck and pregnancy that no row names) has an ASSUMPTION, linear in the field: 3 1/s at 3 T, 4 in the
cerebellum, 0.2 in fluid. `with_r2_prime(maps, "measured")` refuses maps that need one, by name.

Lesions: those of multiple sclerosis have 0.85 of the R2' of white matter (8.5 and 7.7 against 9.5 1/s,
10.1136/jnnp-2012-302541). Stroke, tumour and oedema keep that of white matter, an infarct that of the
myocardium, damaged cartilage, a fatty liver, a cancer of the breast and a worn or slipped disc that of the healthy tissue: ASSUMPTIONS.
Blood, calcium and iron have [their own](#blood-calcium-and-iron-haemorrhage-brain_iron-tissue_susceptibility).

`record["r2_prime"]` holds the rate, the source and `clipped` for each tissue. `clipped` says that the measured T2* is longer than
the T2 of the twin, so R2' is 0 and T2* stays T2: white matter, spleen and renal cortex at 1.5 T.
Two gradient echoes of the patient give the tabled T2* within 3 %, and the centre of a spin echo does not change (tests).

### Blood, calcium and iron (`haemorrhage`, `brain_iron`, `tissue_susceptibility`)

```python
from spectramr_io.haemorrhage import insert_haemorrhage, insert_microbleeds
from spectramr_io.brain_iron import with_iron
from spectramr_io.tissue_dephasing import with_r2_prime
from spectramr_io.tissue_susceptibility import carry_susceptibility

maps = insert_haemorrhage(maps, mask, age_days=2.0)          # or insert_microbleeds(maps, 10, seed=1)
maps = insert_lesion(maps, other, kind="calcification")
maps = with_iron(maps, load=1.5)                             # last, as it renames the deep grey matter
maps = carry_susceptibility(with_r2_prime(maps))             # T2* and field
```

None of it is there unless it is called. The first three change T1, T2, PD and ADC (iron only the labels); the scan
sees T2* and field only after the last line. `with_r2_prime` gives blood, calcium and iron `142 |chi|` 1/s at 3 T, linear in the field: the
slope was measured in deep grey matter (142 +- 24 1/s per ppm, 10.1002/mrm.70034) and is an ASSUMPTION for blood and
calcium. `carry_susceptibility` adds the dipole field of `chi` to `TissueMaps.b0_hz`, on the grid of the maps and with
the convolution of `patient_b0`; a ball has its closed-form field within 5 percent at 1 mm cells (tested to 10). A stack holds the bodies it
shows, which end at its first and last layer. A single slice does not say how far they reach: they are taken as round, as
far above and below the slice as they are wide.

| Label | Age, days | chi, ppm | T1, T2 over white matter |
|---|---|---|---|
| `haemorrhage_hyperacute` | 0 to 1 | 0.57 | 1.3, 1.5 |
| `haemorrhage_acute` | 1 to 3 | 1.30 | 1.3, 0.6 |
| `haemorrhage_early_subacute` | 3 to 7 | 1.14 | 0.45, 0.55 |
| `haemorrhage_late_subacute` | 7 to 14 | 0.40 | 0.45, 2.0 |
| `haemorrhage_chronic`, fluid | from 14 | 0 | 3.0, 5.0 |
| `haemosiderin`, its rim of 2 mm, and `microbleed` | from 14 | 0.71 | 1.1, 0.5 |
| `calcification` | - | -0.208 | 1.0, 0.6 |
| `globus_pallidus`, `putamen`, `caudate`, `thalamus` | - | 0.155, 0.129, 0.078, 0.012 | their own |

Ages and `chi` of blood: haematomas of 42 patients (10.1002/jmri.25143). Whether T1 and T2 are long or short: Bradley 1993
(10.1148/radiology.189.1.8372185); how much is an ASSUMPTION, as are PD, ADC, the thickness of the rim, and a fifth of the
R2' where the cells have dissolved (late subacute). Calcium: the walls of intracranial arteries
(10.1038/s41598-023-30745-2). Iron: 13 brains, 0.00089 ppm per mg/kg (10.1016/j.neuroimage.2012.05.049). Blood is
paramagnetic, calcium diamagnetic, so their fields have opposite signs. `blood_products.magnetic_table()` lists every value.

`insert_lesion` takes each stage and `calcification` as a kind; only `insert_haemorrhage` gives old blood its rim. A microbleed
has a radius of 1 to 2.5 mm (assumption) and is refused on cells it does not fill. `with_iron` names the nuclei by the place
of the cell in the analytic brain (the split of the lentiform nucleus is an assumption) and is refused for measured maps. `load` multiplies the
iron, one number or one per nucleus; no rule for age or disease is built in. The hippocampi of a brain that has them stay deep grey matter. A named nucleus keeps the perfusion, permeability,
anisotropy, kurtosis and physiological noise of deep grey matter; `tissue_pools` has no row for it and refuses it by name. A rendered patient has no blood: there is no
`haemorrhage` pathology of `PatientSpec`, only the lesion and the [course](#disease-over-time-patient_course).

Limits: the stages change at once and not from the rim inwards; one susceptibility per label, no layers of settled blood; R2'
is a rate, not the static dephasing around each body, though the field between the cells of the grid is summed by the scan; vessels and veins have none.

`volume_b0(spec, slices=..., slice_mm=...)` is the field of a slab, `(slices, h, w)`, with a shim that also
has terms along z.

## Measured brains and tumour growth

A measured image, rather than measured maps, goes through `docs/measured-object.md`.
A real scan is held against its simulation with `docs/scan-comparison.md`.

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
and long-axis scaling of the wall, rigid outside it); a womb moves rigidly with its centre; the others do not move. The change of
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

A day does not depend on the days that come after it.

* **tumour** (`tumour_course`): the reaction-diffusion growth below, from a 2 mm seed in white matter. Half of the added
  cell area (the integral of the density) displaces tissue radially: `r^2 = r0^2 + area/pi`, whose
  Jacobian is 1, so tissue outside keeps its area. Skull and scalp do not move; what is pushed into them
  is lost, the outer CSF first, and what is drawn away from them leaves CSF. Ventricles are not preferentially compressed.
* **a tumour the maps hold** starts from a density that agrees with its labels (`tumour_start.held_density`): within
  the bounds of each compartment the one that growth comes to, and outside the tail of a front,
  `exp(-r / sqrt(D / rho))`. The equation alone would thin out a small dense tumour, as its cells wander off faster than they
  divide. So the density the tumour held at the start is kept as a floor that only treatment lowers (assumption): untreated, no compartment recedes.
  The compartments are therefore wider or narrower than a front of these `rho` and `D` would have them.
* **treatments** (tumour only, `patient_treatments.TREATMENTS`): `radiotherapy` leaves
  `exp(-alpha d - beta d^2)` of the cells per fraction (60 Gy in 30 fractions [42], alpha/beta 10 Gy [43],
  alpha 0.03 /Gy assumed), `chemotherapy` kills at a constant rate on 5 of 28 days [42] (rate assumed),
  `surgery` turns the tissue of density 0.8 and above, plus `margin_mm`, into a fluid cavity. A visible tumour
  (density 0.16) need not have such tissue: at the default growth, most that grow from a seed in
  a healthy patient are below 0.8 everywhere at day 360. The surgery then
  removes nothing, with a warning. `record["course"]["surgery"]` holds the day and the `removed_area_mm2` (of a stack
  `removed_volume_mm3`) of each surgery done.
* **dead tissue**: cells killed by radiotherapy stay and leave with a time constant, `Radiotherapy(clearance_days=60)` (assumption; 0
  takes them away at once). They count to the density and to the mass effect. Where they outnumber the living and have a density of 0.3 or more
  (assumption) the tissue looks like the necrotic core; `record["course"]` has its size, `necrotic_area_mm2`. They do not hinder
  regrowth. Cells killed by a drug leave at once, and healthy tissue is not harmed.
* **stroke** (`stroke_course`): ADC, T2, T1 and PD run between the table's stage ratios. ADC is 0.58 from 1 h to day 4,
  1 at day 10 (pseudo-normal) and 1.48 from day 90; T2 follows the hourly slope to 9 h and rises to the
  chronic ratio. From day 30 to 90 the deepest 30 percent of the lesion becomes a fluid cavity. The knot
  times and the cavity share are assumptions.
* **the size of an infarct** over that at the start is 1.78, 0.96 and 0.82 on days 5, 30 and 90, the volumes of 18 patients (19.3, 34.3, 18.6 and
  15.9 mL, 10.1161/STROKEAHA.107.512269), and 1.5 on day 1 (assumption). A fifth of the expansion after a day and a third after a week is swelling
  (10.1161/STROKEAHA.118.020788), which pushes tissue out; the rest is tissue that dies around the first infarct, on its side
  of the brain. Afterwards the lesion contracts, what lies around closes in, and CSF fills the room at the skull. A slice takes the 2/3 power of
  the volumes. Every infarct follows the same curve.
* **`options=StrokeCourse(reopened_day=0.25, territory="MCA", ventricle=0.5)`**: after an artery reopens the infarct grows by 0.29 of what it would, the
  medians of 8.12 and 27.85 mL to day 5 with 90 percent reperfused or less (10.1148/radiol.2015151586, 35 patients). A
  `territory` holds the infarct inside the half planes of the twin, which are not an atlas. `ventricle` is the share of the lost tissue whose room the
  nearest ventricle takes (assumption). All are off by default.
* **white_matter_disease** (`white_matter_course`): from the lesions the maps hold, or 5 mL along the ventricles (assumption), it grows outwards in white matter by
  0.56 mL a year (0.06 to 1.06, 10.1212/WNL.0000000000201205). A slice takes its share of 36 mm of height (assumption).
* **multiple_sclerosis** (`ms_course`): 3 to 8 new lesions a year for as long as the course runs (mean 5.5), of 2 to 6 mm radius. Each grows and
  is labelled `ms_enhancing` for 28 days, then shrinks to 60 percent with a time constant of 56 days
  (all assumptions). The rate does not fall with the years. Lesions the maps already hold stay.
* **haemorrhage** (`haemorrhage`): a haematoma of 8 to 18 mm radius in white or deep grey matter, or the one the maps hold, in the
  [stages](#blood-calcium-and-iron-haemorrhage-brain_iron-tissue_susceptibility) of its age. Its volume pushes tissue aside; from day 14 to 90 it falls to 30 percent
  (assumption). The oedema around it has 1.18 times the volume of the blood on day 1 and 2.26 on day 12
  (10.1161/STROKEAHA.110.590646, the days of the first MRI assumed) and is gone on day 60 (assumption).
* **bleeding into a lesion**: `course(..., bleeding=Bleeding(day=2, radius_mm=5, count=1))` for a stroke (haemorrhagic
  transformation) or a tumour, in its core before its rim before its oedema. One large body is a haematoma, many of 1 mm are
  petechiae. It ages from its day on and pushes nothing. How often lesions bleed is left to the caller.

`play(method="tissues")`, the fast sum, takes at most 64 tissues. A rendered patient, also with a tumour or MS, has fewer; a soft
lesion edge (`insert_lesion`, whose default `edge_mm` is 1) and a `course` make hundreds to thousands of values and are
refused. Give `edge_mm=0`, or play them with `method="cells"`, best on a GPU.

### Several diseases in one course (`course_together`)

```python
course(maps, [0, 60, 200], kind="tumour", seed=1,
       also=[CourseDisease("multiple_sclerosis"), CourseDisease("stroke", options=StrokeCourse(territory="PCA"))])
```

Each disease runs as if it were alone. On every day the tissue is pushed by each mass effect in turn, a lesion moves with the pushes of the others, and lesions
overlap by the rule `combined` above (assumption). The diseases do not change each other's rate, no treatment of one acts on another, and a kind
comes once. `record["course"]["diseases"]` has the numbers of each.

### The years of a dementia (`dementia_course`)

`dementia_course(PatientSpec("brain", "dementia", 3), [0, 1, 2], render)` renders one patient at a severity that rises, so nothing moves by
chance. The hippocampus loses 4.66 percent a year, or 1.41 with `DementiaCourse(per_year="ageing")` (10.1016/j.neurobiolaging.2008.01.010); the
ventricles and the cortex follow the table of the severity, which is linear in time (assumptions). Past a severity of 1 it is refused.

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
smoothly; it is not anatomy ([crossing fibres and an anatomical layout](patient-structure.md#crossing-fibres-kurtosis-and-restriction-tissue_fibres)). `adc_along(tensor, b_tensor)` is `tr(B D) / tr(B)`, the map to put in
`adc` before a scan with that b-tensor. Its mean over three orthogonal directions is the scalar ADC.
The twins themselves stay scalar.

`uptake(maps, minutes, dose)` shortens T1 and T2 by `r C_t` with the extended Tofts model and the
biexponential plasma input of [44]. `PERMEABILITY` (Ktrans, v_e, v_p per tissue) and `RELAXIVITY`
(gadoterate by field, of the order of [45], not re-read) are assumptions. A tissue of the maps without a row is refused by name,
so outside the brain give `permeability=`, with `(0, 1, 0)` for a tissue that takes up nothing. The table given replaces the default, so extend it with
`{**PERMEABILITY, ...}`. Drawn vessels need a row for `blood` too: `(0, 1, 1 - haematocrit)`, since its plasma holds the agent. Maps of a tumour rendered with
`contrast_agent` are refused.

## Perfusion (`tissue_flow`)

Every value here is an **assumption** (`PERFUSION`, `CBF`, `D_STAR` = 10e-3 mm^2/s, blood T1,
labelling efficiency, partition coefficient). The tables hold the brain and its lesions. Any other perfused tissue is refused by
name until you give it a value, 0 included; fluids, fat, cartilage, meniscus, blood outside its vessels and calcium count as 0 (`tissue_ops.UNPERFUSED`).

* **IVIM** [46]: `S(b)/S(0) = (1 - f) exp(-b D) + f exp(-b D*)`. `ivim(maps)` returns the tissue and
  blood pools as a `Slab`, whose layers `scan` adds, so every b-value of a sequence is exact; apply it
  last. `ivim_adc(maps, b)` is the apparent ADC map at one b, for `play` and for volumes. With `f = 0`
  both leave the maps as they were. Blood takes the tissue's T1 and T2.
* **pCASL** [47]: `asl_pair(maps, label_s, delay_s)` returns control and label maps, the label lacking
  `dM = 2 alpha f T1b exp(-PLD / T1b) (1 - exp(-tau / T1b)) M0 / lambda` in proton density (1.5 and 3 T).
  All blood is assumed to have arrived, and the readout's saturation is that of tissue: exact for a long
  TR only.
* Through-slice inflow (time of flight) is `blood_flow`.

### Abdomen and pelvis (`body_perfusion`)

`PERMEABILITY`, `PERFUSION` and `CBF` hold the lesions of the abdomen and the pelvis, so `uptake`, `ivim` and `asl_pair` change them. The healthy organs are not among
the defaults, which refuse them by name; `uptake(maps, 1.0, permeability=body_perfusion.PERMEABILITY)` has both, and so have `ivim(fraction=body_perfusion.PERFUSION)`
and `asl_pair(cbf=body_perfusion.CBF)`. These tables state 0 for `WITHOUT_VALUE`, a cancer of the prostate and marrow among them: a gap, not a finding. Every number is an **assumption**, chosen for the order of the curves:

| Tissue | Ktrans, 1/min | v_e | v_p | Flow, ml / 100 g / min | IVIM fraction | Curve |
|---|---|---|---|---|---|---|
| `renal_cancer` | 1.2 | 0.16 | 0.22 | 200 | 0.18 | above the liver at 40 s, washes out |
| `cirrhotic_liver` | 0.2 | 0.34 | 0.08 | 80 | 0.14 | slower than a healthy liver |
| `liver_metastasis` | 0.05 | 0.3 | 0.02 | 30 | 0.06 | below the liver |
| `haemangioma` | 0.09 | 0.65 | 0.03 | 40 | 0.1 | fills over minutes, brighter than the liver at 10 min |
| `pancreatic_cancer` | 0.08 | 0.35 | 0.03 | 35 | 0.07 | below the pancreas |
| `prostate_hyperplasia` | 0.28 | 0.28 | 0.06 | 45 | 0.08 | early, more than the peripheral zone |
| `fibroid` | 0.25 | 0.28 | 0.07 | 60 | 0.09 | below the wall of the uterus |
| `endometrial_cancer` | 0.12 | 0.25 | 0.04 | 45 | 0.06 | below the wall of the uterus |
| `liver` | 0.3 | 0.26 | 0.1 | 110 | 0.2 |  |
| `spleen` | 0.8 | 0.25 | 0.2 | 150 | 0.12 |  |
| `renal_cortex` | 1.2 | 0.3 | 0.25 | 300 | 0.2 | brightest early |
| `renal_medulla` | 0.4 | 0.3 | 0.12 | 80 | 0.12 |  |
| `pancreas` | 0.7 | 0.25 | 0.13 | 120 | 0.18 |  |
| `adrenal` | 0.6 | 0.25 | 0.12 | 120 | 0.12 |  |
| `bowel` | 0.3 | 0.25 | 0.08 | 50 | 0.1 |  |
| `prostate_peripheral` | 0.12 | 0.25 | 0.03 | 20 | 0.05 |  |
| `prostate_transition` | 0.2 | 0.25 | 0.05 | 30 | 0.07 |  |
| `myometrium` | 0.4 | 0.3 | 0.1 | 90 | 0.12 |  |
| `junctional_zone` | 0.2 | 0.25 | 0.06 | 60 | 0.08 |  |
| `endometrium` | 0.18 | 0.3 | 0.05 | 50 | 0.08 |  |
| `cervix` | 0.18 | 0.3 | 0.05 | 40 | 0.07 |  |
| `ovary` | 0.2 | 0.3 | 0.05 | 40 | 0.07 |  |

A cyst, a wide renal pelvis, ascites, a stone, a wide duct and an ovarian cyst take up nothing. The arterial and the portal supply of the liver are one, the kidneys do not
excrete the agent, and a rim that enhances first is not drawn.

### Labelled blood that is late (`perfusion_kinetics`)

`asl_series(maps, Labelling((0.5, 1.0, 1.5, 2.0), label_s=1.8))` returns a control and a label object per delay, with the truth
`cbf` and `transit_s` on the cells. Blood reaches a tissue after its transit time and relaxes there with the T1 of the
tissue: the general kinetic model of Buxton et al. 1998 (10.1002/mrm.1910400308; abstract read, equations recalled and tested
against an integration of the equation they solve). `kind="pulsed"` takes one label at t = 0 with the delays as inversion times.

`TRANSIT` is 1.46 s in cortical and 1.32 s in deep grey matter (**source**: Juttukonda et al. 2021,
10.1016/j.neuroimage.2021.117807, 36 to 90 years) and 1.815 s in white matter (**derived**, the mean of its two parts).
**Assumptions**: cerebellum and brainstem 1.4, tumour rim 1.5, tumour core and enhancing plaque 1.8, oedema and plaque 1.9,
infarct 2.5 s; the efficiency 0.98 of a pulsed label. `cbf` and `transit_s` replace them, by tissue or as maps, and a tissue
without flow needs no `transit_s`. Left out: the
signal of labelled blood in the arteries before it reaches the tissue, dispersion of the bolus, and label lost to the pulses of
a long readout.

### First pass of a contrast bolus (`first_pass`)

`first_pass(maps, times_s, Bolus(dose=0.1))` returns the object at each time, to be scanned by any sequence, with the truth
`cbf`, `cbv`, `mtt_s` and `arrival_s` on its cells, the arterial input and the concentrations. The tissue curve is the
arterial input convolved with CBF times a residue function (`exponential`, `box` or `triangle`), MTT = CBV / CBF. The agent
raises R2* by 32 1/s per mmol per litre of tissue at 3 T (**source**: 10.1007/s10334-016-0567-y, abstract read), a quarter of it as R2,
which a spin echo sees too; the rest goes to `r2_prime`. Before the bolus the object is the one given.

**Assumptions**: `CBV` 4.0 (cortical grey), 3.7 (deep grey), 3.5 (cerebellum and brainstem), 2.0 (white matter), 9.0 (tumour rim),
1.5 (tumour core, oedema, infarct), 1.7 (plaque), 2.5 (enhancing plaque) ml / 100 g; arrival later by 4 s in an infarct, 1 s in a tumour
core, 0.5 s in white matter; relaxivity in proportion to the field; the quarter; a gamma-variate input that peaks after 4.5 s, whose area is
dose x 70 kg over a cardiac output of 6 l/min; haematocrit 0.45 in arteries and 0.25 in capillaries; density 1.04 g/ml.

`leakage=True` lets the agent cross where `PERMEABILITY` says so and shortens T1 and T2 there. Left out: recirculation, a loss
that is not linear in the concentration, the agent in drawn vessels (their blood stays as it was), the T1 effect of agent
that stays in the capillaries, and the field around large vessels. A frame costs about 1.4 ms for a slice of 256 x 256 cells on two cores.

## Volumes (`patient_volume`)

`render_volume(spec, matrix=..., fov_mm=..., slices=..., slice_mm=..., field_t=..., device=...)` returns
one `TissueMaps` per slice; slice `slices // 2` is at the reference height and equals `render_patient`
bit for bit. MS lesions, infarcts and tumours are 3-D bodies that end away from their centre; an
infarct stays inside the tissues of its territory, so its area can be larger off centre where the
centre slice cuts a ventricle. A knee defect is round in a volume (its arc shrinks with height), while
`render_patient(slice_index=...)` keeps the same arc on every slice it cuts, as before. A volume
reaches 60 mm (brain, neck, shoulder, hip; 100 for a brain with `sinuses` or `true_shape`), 30 mm (knee), 260 mm (fetus, whose womb reaches 235 mm up) or 160 mm (the rest) from the reference slice. Slices are point samples.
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

* The rendered ADC is a scalar; anisotropy, crossing fibres and kurtosis exist only through `tissue_micro` and
  [`tissue_fibres`](patient-structure.md#crossing-fibres-kurtosis-and-restriction-tissue_fibres), perfusion only through
  `tissue_flow`, `perfusion_kinetics` and `first_pass`. Blood flows only through `blood_flow` (one velocity),
  `velocity_field` and `patient_motion.blood_outflow`, cerebrospinal fluid only through `csf_flow` and `csf_slab`.
* Territories are sectors bounded by straight lines, not the arterial atlas [12].
* A rendered chronic stroke shows no tissue loss; one that has gone through a `course` does. Tumour oedema does not
  infiltrate the cortex.
* Enhancement exists only as a change of T1. Microbleeds, calcium and the iron of the nuclei are put into rendered maps
  (`haemorrhage`, `insert_lesion`, `brain_iron`, the calcium of a plaque by `vessel_disease`), not drawn by `PatientSpec`.
* The organs of an abdomen and a male pelvis are simple solids, some without an end along z, unless `details=("true_shape",)` or a disease that needs it asks for more.
* A brain has no sinuses, ears, face or hippocampi unless `details` asks for them.
* The maps are of water and fat. Sodium, metabolites and T1rho have [modules of their own](nuclei-and-spectra.md), and so have
  heating, lung function, other nuclei, EEG with fMRI and small animals ([patient-branches.md](patient-branches.md)).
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

For the breast, spine, neck, shoulder, pancreas and pregnancy (3 T, ms; *assumption*):

| Tissue | T1 | T2 | Source |
|---|---|---|---|
| fibroglandular | 1256 | 46 | [51], 15 women |
| vertebral marrow | 586 | 49 | [48], L4 |
| nucleus, annulus of a disc | *1500*, *900* | 138.4, *45* | [52], grade I, median |
| cord, white and grey matter | 876, 973 | 73, 76 | [53], cervical |
| thyroid | 778 | *70* | [54], healthy people |
| tendon | *700* | *20* | - |
| pancreas, myometrium | 725, 1514 | 43, 79 | [48] |
| placenta | 1825 | 60 | [55], 24 to 37 weeks |
| fetal white, grey matter | *2400*, *2000* | 215, 146 | [56], 23 to 37 weeks; the grey is the deep grey, taken for the cortex too |
| amniotic fluid, fetal body | *3500*, *1500* | *1000*, *90* | - |

For an abdomen and a pelvis of true shape (3 T; lesions as ratios to the tissue in brackets; *assumption*):

| Tissue | T1 | T2 | ADC, 1e-3 mm^2/s | Source |
|---|---|---|---|---|
| bile | *2400* | *500* | *2.8* | - |
| adrenal | *1000* | *65* | *1.2* | - |
| seminal vesicle | *1900* | *160* | *1.7* | - |
| endometrium | 1453 | 197.5 | *1.4* | [48], 10.4274/dir.2021.21884 |
| junctional zone | *1250* | *45* | *1.1* | - |
| cervix | 1616 | 83 | *1.6* | [48] |
| ovary | *1500* | *95* | *1.4* | - |
| renal cyst (urine) | *0.8* to *0.95* | *0.5* to *0.8* | *0.9* | - |
| renal cancer (renal cortex) | *1.2* to *1.45* | 1.04 to 1.39 | *0.85* | 10.1186/s40644-019-0222-8 |
| renal cancer necrosis (fluid) | *0.75* to *0.9* | *0.25* to *0.4* | *0.75* | - |
| hydronephrosis (urine) | *1* | *1* | *1* | - |
| cirrhotic liver (liver) | *1.15* to *1.4* | *1.15* to *1.35* | *0.85* | - |
| cirrhotic nodule (liver) | *0.9* to *1* | *0.8* to *0.92* | *0.85* | - |
| ascites (fluid) | *1.1* to *1.3* | *0.9* to *1.3* | *1* | - |
| gallstone (bile) | *0.2* to *0.3* | *0.02* to *0.03* | *0.3* | - |
| pancreatic cancer (pancreas) | 2.11 | 1.35 | 1.35 | 10.3389/fphys.2020.00008 |
| dilated duct (bile) | *1* | *1* | *1* | - |
| liver metastasis (liver) | 1.99 | 1.54 | *0.95* | 10.1148/radiol.2016152037 |
| haemangioma (liver) | 3.12 | *3.5* to *4.5* | 1.37 | 10.1016/j.ejro.2020.100312, 10.1186/s12880-022-00873-8 |
| prostate hyperplasia glandular (transition) | *1.05* to *1.2* | *1.4* to *1.8* | *1.25* | - |
| prostate hyperplasia stromal (transition) | *0.85* to *0.95* | *0.6* to *0.75* | *0.8* | - |
| fibroid (myometrium) | *0.8* to *0.95* | 0.75 | 0.63 | 10.21037/qims-23-1663 |
| ovarian cyst (fluid) | *0.95* to *1.2* | *0.8* to *1.2* | *0.95* | - |
| endometrial cancer (endometrium) | *0.95* to *1.05* | 0.52 | *0.6* | 10.4274/dir.2021.21884 |
Metastases vary by the 4 percent of a patient only. The renal cancer ratios are of 1.5 T and the haemangioma study does not name its field.

The myometrium is that of women who are not pregnant. T2 of the fetal brain falls with age and the twin holds the mean. All PD and
ADC of these tissues are assumptions, as is the exponent of the field in T1 (that of white matter for cord and
fetal brain, of fat for marrow, 0 for amniotic fluid, of muscle for the rest). A cancer of the breast has 1183 over
1256 ms in T1 (not significant) and 68 over 46 ms in T2 [51]; its ADC, 1.03e-3 mm^2/s in 10 622 lesions [57], is a ratio to the assumed ADC of the gland.
The nucleus has 0.83 to 0.56 of the T2 of grade I at grades II and III, and 0.38 to 0.37 at IV and V [52]; T1, ADC
and everything of a herniation are assumptions. Exchanging pools (`tissue_pools`) are not known for these tissues, so
magnetisation transfer and CEST are refused by name unless you give `values=`.

### Published values in the place of assumptions (`published_values`)

`with_published(maps)` puts measured values where the table above holds an assumption (at 3 T, on maps as they are rendered), and scales each cell, so that the patient's own deviation stays. It is off unless called, and
`record["published"]` lists what changed with its DOI. `PERFUSION`, `CBF`, `PERMEABILITY` and `ANISOTROPY` of the same module go into `ivim(fraction=)`, `asl_pair(cbf=)`, `uptake(permeability=)` and
`diffusion_tensor(anisotropy=)`; each takes a table of your own as well. "Held" is the default.

| Value | Held | Published | Read in (abstract, unless said) |
|---|---|---|---|
| spleen T1 / T2 | 1328 / 61 ms | the same | doi:10.1148/radiol.2303021331: no longer an assumption |
| lung T1 | 1300 ms | 1002 ms | doi:10.1002/jmri.25487 |
| transition zone of the prostate T1 / T2 / ADC | 1700 / 85 ms / 1.3e-3 | 1800 / 65 ms / 1.13e-3 mm^2/s | doi:10.1148/radiol.2019181705 |
| ADC of spleen, liver, 1e-3 mm^2/s | 0.8, 1.2 | 0.83, 1.32 | doi:10.1148/radiol.13130819, doi:10.1002/jmri.23519 |
| ADC of renal cortex, medulla | 1.9, 1.8 | 2.38, 2.28 (with flow) | doi:10.1002/mrm.30396 |
| ADC of marrow | 0.5 | 0.60 | doi:10.1016/j.mri.2014.07.009 |
| ADC of the placenta, of frontal white matter of a fetus | 1.7, 1.7 | 1.94, 1.64 | doi:10.1038/s41598-024-73902-x (full text) |
| density of tumour, oedema, 4.5-day stroke over the other side | 1.1, 1.1, 1.05 | 1.15, 1.11, 1.08 | doi:10.3389/fneur.2019.01333 (full text; one patient each) |
| liver metastasis T1 / T2 over liver | 1.4 to 1.9 / 1.7 to 2.4 | 1.99 / 1.54 | doi:10.1148/radiol.2016152037 |
| infarct T1, day 2 / after a year; T2 at 48 h | 1.27 / 1.18; 1.39 (dogs) | 1.11 / 1.17; 1.31 (people, 1.5 T) | doi:10.1007/s10554-018-1467-1, doi:10.1161/circimaging.112.973222 |
| oedema around an infarct T1 / T2 | 1.12 / 1.3 | 1.24 / 1.45 (dogs) | doi:10.1016/j.jcmg.2012.01.016 |
| perfusion fraction of a high-grade glioma, marrow, renal cortex, medulla | 0.1, none, none, none | 0.127, 0.14, 0.21, 0.15 | doi:10.3174/ajnr.a3686, doi:10.1016/j.mri.2014.07.009, doi:10.1002/mrm.30396 |
| blood flow of grey, white matter; enhancing MS lesion | 60, 22; 30 | 50, 23; 22.9 ml / 100 g / min | doi:10.1002/jmri.26773, doi:10.1097/rli.0b013e31823bfc97 |
| K^trans of a glioblastoma, enhancing MS lesion, muscle | 0.25, 0.05, 0.01 | 0.072, 0.0098, 0.06 1/min | doi:10.3171/2014.5.jns132279, doi:10.1097/rli.0b013e31823bfc97, doi:10.1016/j.mri.2020.01.010 |
| anisotropy of myocardium, infarct | none | 0.22, 0.15 (FA 0.36, 0.25) | doi:10.1148/radiol.2021203208 |

The held K^trans of a tumour is 3.5 times the published one, and the held one of an enhancing MS lesion 5 times: scans with contrast agent show too much with the defaults. The liver metastases have a longer T1 and a shorter T2 than the held lesion.

`with_published` leaves healthy brain tissue alone. `PatientSpec("brain", ..., tissue_scale=brain_t1_scale())` gives it, at 3 T, the T1 of one inversion-prepared study (doi:10.1007/s10334-008-0104-8, abstract):
white matter 838 ms (832 held), cortical grey matter 1607 (1331 held), deep grey matter 1364, the mean of putamen and caudate (`derived`). Lesions follow their host. The cerebellum was not measured and keeps
its T1. Why: [the signals of 11 people](measured-object.md).

**Looked for and not found**, so still assumptions: T1 and T2 of the annulus of a disc and of a tendon, T1 of its nucleus, T2 of the thyroid, T1 and T2 of amniotic fluid, the ADC of all of these and of the pancreas at 3 T; T2 of the lung (only T2*), T1 and T2 of bowel and urine; density of every trunk tissue, of a tumour's core and of an infarct; T1 of a subacute and of a chronic stroke (1.42 is published for restricted diffusion in the first seven days, doi:10.1016/j.jstrokecerebrovasdis.2023.107383, whose stage is
the acute one here); ADC of cartilage, meniscus and joint fluid in numbers that an abstract gives; ADC of infarcts, liver lesions and bowel; the perfusion fraction and D* of normal grey and white matter region by region; blood flow of a tumour's rim, core and oedema by arterial spin labelling; fractional anisotropy of brain tissue and lesions as means; v_e of every tissue but muscle.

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
* [51] Chen et al., Radiology 290(1):33-40, 2019, doi: 10.1148/radiol.2018180836 (abstract read).
* [52] Yang et al., BMC Musculoskelet. Disord. 23:1135, 2022, doi: 10.1186/s12891-022-06040-y (table 2: 3 T, 39 people, 195 discs).
* [53] Smith et al., Magn. Reson. Med. 60(1):213-219, 2008, doi: 10.1002/mrm.21596 (abstract read; the inversion-recovery values).
* [54] Liu et al., Endocr. Connect. 7(12):1315-1321, 2018, doi: 10.1530/EC-18-0175 (table 1; a look-locker sequence, which reads T1 low).
* [55] Stout et al., Placenta 114:124-132, 2021, doi: 10.1016/j.placenta.2021.08.058 (abstract read; 31 women, breathing air).
* [56] Ge et al., J. Magn. Reson. Imaging 63(3):748-758, 2026, doi: 10.1002/jmri.70164 (abstract read; 52 fetuses at 3 T).
* [57] Surov et al., BMC Cancer 19:955, 2019, doi: 10.1186/s12885-019-6201-4 (abstract read).
* [58] Leon et al., Pediatr. Radiol., 2018, doi: 10.1007/s00247-018-4213-x (read; volume against week, R^2 0.75).
* [59] Hadlock et al., Radiology 181:129-133, 1991 (read; weight against week).
* [60] Relation of Baker et al. 1994 as quoted in doi: 10.64898/2026.01.16.26344259 (a preprint; the original was not read).
* [61] Brace and Wolf 1989, as reviewed in J. Ultrasound Med. 30:1573, 2011, doi: 10.7863/jum.2011.30.11.1573 (the review was read).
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
* Tang Y. et al., The construction of a Chinese MRI brain atlas: A morphometric comparison study between
  Chinese and Caucasian cohorts, NeuroImage 51 (2010) 33-41, doi:10.1016/j.neuroimage.2010.01.111.
* BrainWeb, MRISIM tissue MR parameters, https://brainweb.bic.mni.mcgill.ca/tissue_mr_parameters.txt
  (no field strength stated).

Reference numbers follow the project's ideation list. The geometry and code are original; no
phantom, atlas or third-party code is included.
