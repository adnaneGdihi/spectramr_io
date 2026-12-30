# Structure of a patient: fibres, details, metal, diseased vessels, your own labels

Options of the [patient twin](patient-twin.md). Each is off by default, and a patient without it keeps its bits. All data is
SIMULATED and supports no diagnostic claim. A number without a source is an assumption.

## Crossing fibres, kurtosis and restriction (`tissue_fibres`)

`fibre_pools(maps, Microstructure(...))` returns the pools of a voxel as a `Slab`, each with a diffusion
tensor of its own in `maps.diffusion`. `scan` adds the signals of the layers, and a line with the b-tensor `B` loses
`exp(-B : D)` in each, so every b-value, direction and encoding of a sequence is exact for these pools.

```python
micro = Microstructure(layout="anatomical", populations=3, seed=0)
kspace = scan(sequence, fibre_pools(maps, micro), scanner).kspace
truth = fibre_truth(maps, micro)     # directions, fractions, FA, MD, MK
```

* **Fibres.** One to three populations to a cell. In each, the water in axons moves along the fibre
  alone, and the water between them with `d (1 - f)` across it, `f` the share of axons (`AXON_SHARE`). `d` is chosen so that
  the mean diffusivity is the `adc` of the maps.
* **Directions.** `layout="anatomical"` lays the corpus callosum (left to right, bending forwards and backwards), the
  corticospinal tract (up and down) and association fibres (front to back) over the brain, each with a share
  that varies smoothly. Next to a ventricle a direction loses its part into the wall. This is a drawing, not an
  atlas or tractography. `layout="synthetic"` is a smooth random field, as `tissue_micro.diffusion_tensor` has.
* **Kurtosis.** A tissue without fibres is two pools `D (1 +- sqrt(K / 3))` of equal size, whose kurtosis at b = 0 is `K`
  (`KURTOSIS`).
* **Restriction.** `axon_radius_um` and `cells={tissue: (share, radius_um)}` put water into cylinders and spheres
  with walls that nothing passes, at the diffusivity that Gaussian phase gives for the pulse
  timing `timing=(delta_ms, Delta_ms)` (`restricted_diffusion`). It holds for that timing only and where the phase is Gaussian: small
  radii or weak gradients.
* **`play`** takes the tensor of one pool in `maps.diffusion`, and all pools at once as [`fibre_compartments`](spin-physics.md#pools).
  `fibre_adc(maps, b_tensor, micro)` gives the apparent diffusivity at one b-tensor, exact at that b-tensor alone.

A scan costs one scan per pool: 11 ms for six pools against 2 ms for the plain maps (128 x 128, 4 coils, V100).

Not in the pools of `scan`: exchange between them, dispersion within a population, T1 and T2 that differ;
[`play(physics=)`](spin-physics.md) has these. Apply
`fibre_pools` last: the operations on slices refuse its pools.

## More of an anatomy (`PatientSpec.details`)

`PatientSpec("brain", "healthy", 3, details=("sinuses", "gyri"))` draws structures that the plain anatomy
leaves out; `list_details()` lists them. The draws of everything else stay as they were.

| Detail | Anatomy | What it adds |
|---|---|---|
| `sinuses` | brain | frontal, ethmoid, sphenoid and maxillary sinuses, ear canals, mastoid air, a face and a neck. A volume then reaches 100 mm from the reference slice instead of 60 |
| `gyri` | brain | a second, finer set of folds in the cortex |
| `hippocampus` | brain | two hippocampi with the temporal horns of the ventricles, 21 mm below the reference slice: `slice_index=-4` shows them |
| `ligaments` | knee | both cruciate ligaments in a notch between the condyles, the patellar and the quadriceps tendon. The reference slice is then the notch; the condyle is some slices away |
| `patellar_cartilage` | knee | cartilage on the back of the patella |
| `pancreas` | abdomen | the pancreas, in the place of fat only; it [follows the breath](patient-twin.md#anatomies) |
| `true_shape` | abdomen, prostate | every organ [as a volume](patient-twin.md#an-abdomen-and-a-pelvis-of-true-shape-true_shape) that begins, ends and joins the next, with ribs, pelvis, ducts and vessels |
| `joined` | abdomen, thorax, prostate, female_pelvis | the anatomy, in the abdomen and the prostate with its `true_shape`, as a part of [one body](patient-twin.md#one-body-connected_body), which turns it on; drawn alone, a thorax then holds a mark of one tissue under its diaphragm |
| `atria` | heart | both atria above the ventricles, with the roots of the aorta and the pulmonary trunk. They empty while the ventricles fill, between the mean volumes of 10.1186/s12968-020-00683-3 (left 68 and 24 ml) |
| `valves` | heart | the four valves as thin discs in one plane, closed at every phase |
| `coronary_arteries` | heart | left main, anterior descending, circumflex and right coronary artery in the grooves of the heart, with the lumens of 10.1161/01.cir.86.1.232 (3.7 to 1.9 mm along the anterior descending). Pixels of at most 1 mm |
| `fetal_organs` | fetus | lungs, heart, liver, stomach, kidneys and bladder in the trunk. The lungs have 21 ml at 23 weeks and 94 ml at 40 (10.1097/00006250-199406000-00010); the shares of the others are assumptions. Drawn within 5 percent |

The sinuses are gas for `patient_b0` and `volume_b0`: the field bends above the sphenoid and the ear canals as in a
head. Every shape is a few ellipsoids of assumed size, the same on both sides. `record["air_ml"]` holds the volume of each cavity.
There is no nasal septum, no eye (but with `true_shape`) and no jaw.

In the heart, courses, shapes and the plane of the valves are assumptions. There are no pulmonary veins and no venae cavae, the leaflets do not open, and the coronary
arteries move with the wall without a motion of their own. In the trunk of a fetus there are no vessels, bowel or ribs. The values of a valve, and all but the ADC of the fetal lung and kidney
(10.1038/s41598-024-73902-x), are assumptions.

`details`, `demographics` and `interaction` go together. The hippocampus takes the size of the head along z, and no loss with age.

### True shapes (`true_shape`)

`details=("true_shape",)` draws a brain, a lumbar spine or a neck whose parts lie where they do in a body, with the sizes that the
plain one of the same seed has. It is another drawing, so its cells are not those of the plain anatomy. All diseases work on it.
On a CPU a healthy one takes 1.1 (neck) to 1.3 (spine) times as long to draw as the plain one, and a brain with a mass that pushes it 2.4 times.

| Anatomy | What it draws | Limits |
|---|---|---|
| brain | a cortex of one thickness on winding sulci up to 23 mm deep; the fissure between the hemispheres with the falx, the corpus callosum, the Sylvian fissure and the insula; thalamus, caudate, putamen, pallidum, hippocampus and amygdala with the internal capsule between them; lateral ventricles with their horns, third and fourth joined by the aqueduct; cerebellum with folia under the tentorium, midbrain, pons, medulla and cord; a skull with marrow, thin at the temples; face, eyes with lens and optic nerve. A volume reaches 100 mm | the sulci are drawn at random, none is a named one; the floor of the skull is two planes; both sides of the deep parts are mirror images; no vessels, cranial nerves or pituitary gland |
| lumbar_spine | a lordosis with a tilted sacrum, bodies with a waist, hollow end plates and their veins, the long, yellow and interspinous ligaments, fat around the sac, a nerve in each foramen, vessels that divide at L4 | no scoliosis, no facet cartilage, ribs or muscles of their own |
| neck | seven vertebrae with discs, arches and joints, vertebral arteries, nerves in the foramina, an open windpipe, cricoid and thyroid cartilage, vocal folds, the throat above them, a gland that tapers | the vertebrae are all alike and in one line; no hyoid, epiglottis, jaw or shoulders |

At 3 T and seed 1 the brain holds 406 ml of cortex, 516 ml of white matter and 149 ml of cerebellum and stem (the plain one 234, 788 and 150). In 406 people of 75 years
the cortex had about 400 ml and cerebellum with stem 141 ml (10.3389/fnagi.2014.00264, mean of men and women). The volume of the white matter has no source here. The thyroid
of the neck has 7 ml; 8.2 ml is a published mean (10.1055/s-2004-825901).

## Diseases of shape

| Pathology | Anatomy | Features | `severity` sets |
|---|---|---|---|
| `dementia` | brain | wide ventricles and sulci, thin cortex, small hippocampi (drawn with it) | all of them; at 0.8 the hippocampus has lost 24 percent |
| `hypertrophic_cardiomyopathy` | heart | a thick wall, thickest at the septum, a small cavity that empties further: ejection 0.67 to 0.73, median 0.69 in 30 patients and 0.60 in 19 controls (children, doi:10.1017/S1047951119002397) | thickness |
| `dilated_cardiomyopathy` | heart | a wide cavity with a thin wall that moves little | width and ejection |
| `hydrocephalus` | brain | all ventricles wide, narrow sulci, the brain near the skull | all of them |
| `spondylolisthesis` | lumbar_spine | L4 and all above it have slipped to the front over L5; the canal bends with them | the way, 5 to 16 mm |
| `ligament_tear` | knee | the anterior cruciate ligament, `stage` `partial` or `complete` | the gap |
| `meniscus_tear` | knee | a cleft of fluid, `stage` `horizontal` or `vertical` | its length |

The first five change an organ as a whole: their `lesion` is empty, and the change is in `record`. Pixels for the two
tears are at most 0.7 mm. All rates and sizes are assumptions, and so are the values of a ligament and a tear.
The `stage` of a dementia is its pattern: `temporal` (the default), `frontal`, whose frontal horns are wider, or `posterior`, with wide atria; the
last two spare the hippocampus (assumptions). Its years are in [`dementia_course`](patient-twin.md#the-years-of-a-dementia-dementia_course).

## Aneurysm and plaque (`vessel_disease`)

Both work on the nets of [`vessel_anatomy`](patient-twin.md#vessels-that-branch-and-join-vessel_net-net_volume-vessel_anatomy).

```python
net = with_aneurysm(willis_net(axes, seed=1), "communicating", seed=1)
layers = paint_diseased_net(layers, "circle_of_willis", net)

net = aortic_net(jets=(Jet("aorta", 0.6, length_mm=40.0),))
layers = paint_diseased_net(layers, "aorta", net, plaques={"aorta": Plaque()}, replaces=("aorta",))
```

* **Aneurysm**: a ball open to the artery through a neck. Maximum diameter 6.29 +- 4.63 mm and neck 3.66 +- 1.37 mm
  (446 people with an unruptured one, doi:10.3389/fsurg.2023.1148274); the means, or drawn with `seed`. `SITES` holds
  the places on the circle of Willis (assumptions). The blood in it takes part in the flow of the net, which has no
  inertia: it is slow in the sac, and there is no jet. `with_exchange(flow, layers, net, SacVortex("communicating", 0.3))`
  (`vessel_vortex`) adds the turn of the blood in the sac, without divergence or net flow; its size is yours to choose. `with_exchange(flow, layers, net, NeckJet("communicating"))` lets blood in
  along the far side of the neck and out along the near one (`vessel_separation`). `lesion` marks the sac.
* **Separation behind a fork**: `with_exchange(flow, layers, net, Separation("internal", "common", strength=1.3))` slows the blood at the outer wall of
  a branch, and turns it round there above a strength of 1. The added flow carries nothing through any section and has no divergence in a
  straight tube. It is a reduced model: strength (0 to 2) and length (2 to 20 radii) are assumptions that no Reynolds number sets, and they hold for the
  whole beat. For wall shear stress, or a stream that develops, bring a solved field with `flow_import`.
* **Plaque**: what a stenosis (`Jet`) takes from the lumen of a net, and the share `outward` by which the wall has grown out:
  fibrous tissue, a lipid core under a cap, calcium. The lumen stays round and central. Values are
  assumptions at 3 T, used at every field. That lipid has a T2 below 42 ms at 3 T is the threshold in doi:10.1186/1532-429X-18-S1-W10.
  No haemorrhage in the plaque and no ulcer.

`record["vessel_diseases"]` holds sizes and volumes.

## Metal implants (`implant_shapes`, `metal_implant`)

```python
device = implant("hip", (70.0, 0.0, 0.0), side=1, metal="titanium")
got = with_implant(maps, device)                    # a slice or a tuple of slices
scanner = replace(scanner, b0_spread_hz=got.b0_spread_hz)
kspace = scan(sequence, got.maps, scanner).kspace
```

An `Implant` is a set of balls, rods and cups (`Ball`, `Rod`, `Cup`), or one of `IMPLANTS`: `hip`, `screw`,
`aneurysm_clip`, `aneurysm_coil`, `dental_crown`. These have the size of such a device, not the drawing of a product.

* **Susceptibility** (`METALS`): titanium 182 ppm, cobalt-chromium 900 ppm, tissue -9.05 ppm (doi:10.1002/mrm.70163). Others
  report 1300 ppm for a cobalt-chromium-molybdenum alloy (Smith et al., Proc. ISMRM 2014, 1678). Stainless steel 6000 ppm and platinum 280 ppm are
  assumptions; steel depends on its grade and on cold work.
* **Inside** the metal there is no signal.
* **Outside** the dipole field of `susceptibility_field`, computed on nested grids about the implant, is
  added to `maps.b0_hz`. Against the closed forms of a ball and of a cylinder along and across the
  field it is within 8 percent of the field at that distance from 3 mm off the surface on. The readout then shifts the image by itself, by `field / bandwidth
  per pixel`, with its pile-up and voids.
* It adds to the field that the maps carry already, such as that of blood (`carry_susceptibility`), in either order.
* **Within a voxel** `b0_spread_hz` takes signal from gradient echoes. The loss assumes a field that is linear across the voxel.
* **RF shielding**: `rf_shielding=(share, reach_mm)` lowers `b1_scale` near the metal by one falling exponential. An
  assumption and off by default. Metal also shields and focuses along its length, which this does not show.

**Distortion across the slice** needs [full pulses](scanner-twin.md#rf-pulses-in-full-pulsesfullpulses) and a stack of layers through the
slice, each with its own field: tissue whose field is off by a kHz is then excited elsewhere, or not at all. With the default hard pulses every
cell of the slice is excited whatever its field, so slices neither bend nor split. No writer makes view-angle tilting, SEMAC or
MAVRIC. Heating, forces and currents are not modelled: nothing here says that an implant is safe in a scanner.

An implant goes into any anatomy of the twin, and a plaque or an aneurysm also into the carotid nets of a neck. Details and fibres are those of the
anatomies named above, and other anatomies refuse them by name.

Cost: one FFT pair of 128^3 per nested grid. One slice of 256 x 256 cells takes 10 to 12 ms on a V100.

## Your own labelled head (`labelled_head`)

**This library ships no atlas and downloads none.** `patient_from_labels` takes a label volume that you have:

```python
layers = patient_from_labels(labels, {0: "background", 1: "csf", 2: "cortical_grey", 3: "white_matter", 7: "gas"},
                             spacing_mm=(1.0, 1.0, 1.0), axes="RAS", field_t=3.0)
layers = carry_b0(layers, maps_b0(layers))
```

You supply:

* an integer tensor of three axes, and the voxel size along each;
* `axes`, the side towards which each index runs (`"RAS"` for a volume in that NIfTI orientation; the axes must be along the body, resample an
  oblique volume first);
* a name from the twin's labels for every integer in it, `background` for the air outside and `gas` for air inside. Without skull, scalp and
  sinuses the field of `maps_b0` lacks them;
* the right to use it. **The licence of an atlas and the consent for a scan are yours to check**, and so is what must be cited with them.

The result is what `render_volume` returns, so scans, lesions, courses, uptake, perfusion, fibres and vessels take
it. T1, T2, PD and ADC are the table's for each tissue, or yours through `values`; there is no variation between people or
within a tissue, and the edges are as hard as the labels. `insert_lesion` and the others see the brain centred in the image.
`maps_b0` is `volume_b0` for maps without a `PatientSpec`; it also serves any stack of slices. The first and the last slice go on
beyond the volume, so let it reach into the air above the head.
