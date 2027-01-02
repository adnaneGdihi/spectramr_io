# Changelog

Versions follow [Semantic Versioning](https://semver.org/). A release tag needs a heading here.

## [Unreleased]

### Added

- In `spectramr_io.subjects.mri`, and as `sio.<name>`: `StampAcquiredExtent`, `RefuseSpatialAugmentationOfPaddedSlice`, `RandomBrightness`, `RandomContrast`, `RandomRicianNoise`, `RandomMotionBlur`, `KSpaceTruncation`, `PhaseShiftTransform`, `TemporalFlipTransform`, `FrameDropoutTransform`, `RandomB0Distortion` and `CoordinateGridTransform`.
- The coil stages for a `Subject`, in `spectramr_io.subjects.mri` and as `spectramr_io.<name>`: `CoilDropout`, `CoilSubset`, `CoilWhitening`, `ESPIRiTSensitivityTransform`, `SVDCoilCompressionOnInput`, `CoilCombineTransform`, `ComplexToRealTransform`, `HardwareUnwarp`, `HomomorphicBiasFieldDecomposition`, `HomomorphicBiasFieldCorrection` and `ForegroundMaskExtractor` (the last on the host only).
- MRI physics stages as plain-argument transforms on `spectramr_io.<name>`: image and k-space
  normalization, noise gate, synthetic lesions and markers, operator-consistent augmentation, the
  ultra-low-field renderer, `TargetScanner` with `spectramr_io.low_field`, `DigitalTwinDegradation`,
  and the acquisition and diffusion metadata loaders.
- Sampling stages for a `Subject`: `PhysicsInformedMasking`, `ComplementaryRepMasking`, `RetrospectiveImageUndersampling`, `MetaTaskUndersample`, `NonCartesianSimulationTransform`, `MRFSpiralTrajectorySimulation`, `AcquiredMeasurement`, `KeptMeasurementCheck`, `PhysicsSynchronization`, `ScoutAcquisitionTransform` and `PhaseResidualTransform`.
- Twelve steps on whole volumes as transforms of a `Subject`, on CPU and CUDA: `CanonicalOrientation`, `RegisterToReference`, `NormaliseToTemplate`, `BrainExtraction`, `Deface`, `N4BiasFieldCorrection`, `GibbsUnringing`, `SusceptibilityUnwarp`, `DiffusionMotionCorrection`, `SeriesMotionCorrection`, `SliceTimingCorrection` and `SpatialSmoothing`.
- `run_chain` and `SubjectsLoader(..., device="cuda")` run a transform that has `apply_device_batch` among the native stages.
- `degrade_volume` runs nine motion axes on multislice stacks and 3-D volumes, on CPU and CUDA: `rigid_motion`, `pulsatile_motion`, `translation_drift`, `sudden_motion`, `random_motion`, `respiratory_motion`, `local_intermittent_motion`, `mechanical_vibration` and `gradient_scaling_drift`.
- `degrade_volume_into` and `gpu_volume.degrade_volume` run `b1_transmit`, `dielectric_b1`, `imperfect_fat_sat`, `imperfect_inversion`, `sar_limited_flip`, `field_contrast`, `gfactor_noise` and `pi_residual_aliasing` on multislice stacks and 3-D volumes, on CPU and CUDA, with slice acceleration and a CAIPI shift for the last two.
- `Degrade`: any degradation of the library on the images of a subject, slice by slice or as a volume, at a fixed severity or one drawn per image, on CPU and CUDA. `degradations()` lists them with their options and inputs.
- `load` and `save` read and write text arrays (`<U`, `|S`) in `.npy` and `.npz`, as numpy does. The readers that fill a numeric buffer still refuse them.
- `run_chain` and `SubjectsLoader(..., device="cuda")` run a transform that has `apply_device_batch` among the native stages, also behind a probability or in a `OneOf`.
- On CUDA, in a call, a `Compose` and `SubjectsLoader(..., device="cuda")`: `PhaseShiftTransform`, `TemporalFlipTransform`, `FrameDropoutTransform`, `RandomMotionBlur`, `DigitalTwinDegradation`, `NormalizeTransform` and a resample to a reference image.
- Nine more degradations on a whole volume (`degrade_volume_into`, `gpu_volume.degrade_volume`), multislice and 3-D, on CPU and CUDA: `b0`, `b0_geometric_distortion`, `bias`, `susceptibility`, `coil_miscal`, `geometric_warp`, `gradient_nonlinearity`, `magic_angle` and `concomitant_phase`.
- `read_twix_pmu`: the ECG, pulse and respiratory signals of a Siemens TWIX measurement and its ECG triggers, on the clock of the readouts.
- `SubjectsLoader(..., device="cuda")` transforms whole batches on the GPU, and a transform called on a `Subject`, `Image` or tensor on CUDA runs there; `Subject.to` and `Image.to` move one.
- Training without spectramr: `VolumeDataset` and `SliceDataset` for a torch `DataLoader`, and torchio's API (`Subject`, `ScalarImage`, `Compose`, the transforms, `SubjectsDataset`, `SubjectsLoader`, the patch samplers, `Queue`, `GridAggregator`) on `spectramr_io`, in `spectramr_io.subjects`. `seed` seeds the random transforms.
- `phase_budget.phase_budget`: the phase of every cell at a sample of a scan, apart by cause (encoding, field of the scanner and of the tissue, concomitant field, pulses, receive coils).
- `phase_phantom`: balls and tubes of known susceptibility in a bath, drawn from a seed, with their field in closed form.
- `phase_scan.acquire_phase`: the echoes of a gradient echo with the phase that the object and the scanner give each of them.
- `field_separation`: the field of an object in ppm from many scanners, known (`invariant_field`) or not (`separate_fields`).
- `nufft3d_forward` and `nufft3d_adjoint`: the 3-D non-uniform FFT of a trajectory in radians per voxel and its adjoint, with sample weights, on CPU and CUDA. `nufft_3d.Points3d` has the adjoint too.
- `degrade_volume` runs `metal_artifact`, `chemical_shift_phase`, `flow_ghosts`, `flow_voids`, `b0_drift`, `gradient_delay`, `gradwarp_residual` and `offres_blur_noncartesian` on volumes and multislice stacks, on CPU and CUDA.

### Changed

- `Subject.history` replays a subclass that keeps its parent's name with that subclass, not with either of the two.
- `CropOrPad` in a CUDA chain takes a batch with no image named `input`.
- 3-D NIfTI volumes (and channel-first stacks of them) are reordered to C order by a cache-blocked, threaded kernel, and `Ghosting`/`Spike` thread the loops around their FFTs; outputs are unchanged.

### Fixed

- `fmri.correct_motion` and `SeriesMotionCorrection` leave out the points within 12 mm of a face of the scan (`spatial.Level.margin_mm`) and compare volumes by `correlation`, a new metric of `spatial.register`. Where the scan cut a simulated head, the fit was off by up to 0.9 mm at low noise and could change with the number of CPU threads; it is now within 0.1 mm. On a real head the largest error went from 0.11 to 0.10 mm. `cleanup.correct_diffusion` and `DiffusionMotionCorrection` have the margin too: on a smooth simulated head, the false affine of a still volume went from 0.7-2.0 to 0.4-0.7 mm.
- A `SubjectsLoader` batch on the host holds the entries a native transform adds, changes or removes; it held those of the subject before the transforms.

## [0.1.4]

### Changed data

- Slices with `profile="shinnar_le_roux"` are 1.39 times as bright: the taps of that kernel summed to 0.72 and now have unit gain, as those of the other two profiles (#355).

### Changed

- `uptake`, `ivim`, `ivim_adc`, `asl_pair`, `asl_series` and `first_pass` refuse a tissue that has no value, by name (#399). It took up no agent and had no blood flow, without a word: a breast cancer did
  not enhance. A brain keeps its bits, except that one with `white_matter_disease` now needs a value for it, and with drawn vessels `uptake` asks for `blood`. **Elsewhere a call needs values**: the tables of
  `body_perfusion` for an abdomen or a pelvis, which keep their bits and state 0 for `body_perfusion.WITHOUT_VALUE`, or your own (`permeability=`, `fraction=`, `cbf=`, `cbv=`, `arrival_s=`).
- `perfusion_kinetics.asl_series` needs no `transit_s` for a tissue whose flow is 0; one with flow is still refused by name.
- The seeded coils of a scan are kept for the next ones, so that the contrasts of a session make them once.
- `play` by cells on CUDA goes through its cells in shares where the device has no room for all of them; it refused such a play. A play that fitted keeps its bits.

### Fixed

- Attributes of a group were lost: `write_h5` stored two attribute info messages in a group with attributes. When h5py then added some, so that there were more than 8, `hdf5_attrs`, `rewrite_h5` and `append_h5` saw none, without a word. The writer stores one, and groups written before are read in full.

### Added

- `fast_spin_echo(restore=True)`: a pulse at the end of the train that turns the last echo back to z, so that fluid is as bright as in clinical T2-weighted scans; `Contrast(restore=True)` is its closed form.
- `play_memory.play_memory(gib)`: a limit for the memory of the plays by cells within it, on CUDA and on the CPU.
- `published_values.brain_t1_scale()` and `BRAIN_T1`: the T1 of a brain at 3 T by an inversion-prepared study, for `PatientSpec(tissue_scale=...)`. Grey matter is then darker in a fluid-suppressed scan, near what people show.
- `first_pass(permeability=)` sets the leakage of each tissue.

## [0.1.3]

### Changed data

- **Every flow scan of a slab changes** (`acquire_volume_phase_contrast`). Blood had the phase of its velocity at the excitation, although it slows down until its velocity is encoded: behind a narrow valve the
  98th percentile of the speed read 6 to 12 % above that of blood on its real way. A cell now is at its place in the middle of the velocity encoding (`VolumeFlow.placed_s`, `record["velocity_at_s"]`), which
  leaves 2 % or less. Flow scans of a slice (`acquire_phase_contrast`) and every other scan of moving blood keep their bits, and a jet in the plane of a slice still reads too fast.
- **Every connected body changes** (`connected_body`). Its chest is the `thorax`: two lungs over domed diaphragms, ribs, airways, great vessels. Abdomen, pelvis and neck have their `true_shape`, so that the liver goes on
  under the dome and the kidneys end below it. Skin, spinal canal, aorta and windpipe meet at the joints, where they stepped; neck and head lie 45 mm further back. All anatomies breathe
  equally deep. `PatientSpec("heart", ...)` in `parts` puts the old chest back, for infarcts and the work of the heart.
- **Every connected body changes around its two lower joints.** Ribs, lungs, stomach, spleen and bowel go on from the chest into the abdomen, where they stepped by 8 to 69 mm, and bowel, hip bones,
  psoas and iliac vessels from the abdomen into the pelvis (17 to 29 mm before, now 2 to 5). The thorax fills 38 to 340 mm (62 before) and its layers in `chest_layers` begin there. With a `heart` for the thorax nothing changes.
- **Every `thorax` changes behind and below.** The back is straight: near both ends the skin cut the spine. The inferior vena cava runs through the liver and beside the aorta, as in the
  `abdomen`; it ended at the dome.
- **Every `thorax` changes.** The trunk and the arteries of the lungs, the ascending aorta and the fork of the airways lie a little elsewhere, so that a wall keeps the two circulations apart in every
  patient and phase. `paint_in_chest` takes `thoracic_aorta` and `pulmonary_arteries` together, where it refused them, and one after the other, where `vessel_flow` failed later. Nets that meet are
  refused by both names. `aorta_flow` takes the `speeds` of other vessels.
- **Every net of the arteries of the lungs changes** (`pulmonary_net`, `add_pulmonary_arteries`, `embolised`). One artery without a branch took all the blood of a lung and tapered to 3.2 mm of radius, where the
  blood reached 7 m/s. The arteries of the upper and middle lobes and of the lingula now leave on the way, each with its share, and no section gets faster than in people; speeds near the fork match
  published 4-D flow. `net.parts` has seven names, and `pulmonary_right` and `pulmonary_left` end in the lower lobes with its share. The two lungs still take 54 and 46 %.
- **The flow of `whole_aorta_net` changes** (its lumen does not). Its walls stored no blood, so the arteries of the arch brought the balance of the organs: they peaked 1.54 times too high and ran backwards
  in diastole. The walls now take blood up in systole and give it back in diastole (`VesselNet.reservoir`), and every end has a beat of its own. Nets without a `reservoir` keep their bits.
  The legs take the measured 31 to 39 % of the blood below the diaphragm by age, where they had 20, and some of it runs back after systole: the aorta below the kidneys had 32 to 42 % of its published speed and has 65 to 76.
- A `subdural_haematoma` with a given `severity` below 0.1 is thinner, down to 2 mm: at 0.02 it was 5.3 mm thick and moved the midline by 2.7 mm, now 2.9 and 1.5 mm. Drawn patients keep their bits.
- `phosphorus`, `deuterium` and proton spectra: an amount of 0 mM of a signal that a tissue does not hold is no line. A 3 T scan of phosphorus refused it, and one of deuterium away from 7 T refused blood given as 0 mM. The record no longer
  lists such a line.
- `interaction="combined"` refuses by name the diseases on which its rule has no effect: a `lumbar_spine` without both a herniation and a degeneration, which raised `KeyError`, and a brain with fewer than
  two diseases with lesions, which was drawn as without the rule. A slab of a spine that begins beside the discs is drawn; it raised `StopIteration`.
- **Every `fetus` changes.** Its placenta held 850 to 1290 ml and its amniotic fluid 2.1 to 2.4 l, some 2.5 times the published volumes, and the fetus a third to a half of its weight. Womb, fluid, placenta and
  fetus now have published volumes for their week (`record["womb_ml"]`); the fetus lies head down with a trunk, two arms and two legs, and the belly bulges over the womb. A volume reaches 260 mm.
  The organs of `details=("fetal_organs",)` no longer cut each other or the skin: they are drawn within 5 percent of `fetal_organs_ml`, where the lungs lacked a fifth.
- `course(also=[...])`: a lesion at the centre of a growing tumour or of another push was drawn up to 2.5 times too large. It goes round the room that the push opens and keeps its size.
- `csf_slab.add_fourth_ventricle` paints the whole ventricle at every height it states, -58 to -32 mm. It refused -56 and -54 mm, and lost up to two thirds of its area where the brain stem ends. Slices above
  about -44 mm keep their bits.
- `fluorine.count_cells`: `error` holds the noise of the reference tube too. The number of cells keeps its bits.
- `vessel_flow` of a net on a CPU: the ways of the blood change by some `1e-9` mm, as logarithms are now those of the native module.

### Added

- A connected body of a woman: `Body(seed, parts=(PatientSpec("female_pelvis", ...),))`, with every disease of that pelvis. `female_pelvis` now reaches 160 mm, 120 before.
- `body_chest.trunk_layers`: chest and abdomen as layers of one stack, so that `whole_aorta_net` goes through the diaphragm with its flow.
- `details=("joined",)` for `abdomen`, `thorax`, `prostate` and `female_pelvis`: an anatomy as a part of one body, which `connected_body` turns on.
- `spin_echo` takes `pulse_ms` (3 as before), for slices below 1.1 mm. The docs state what [resolution below a millimetre](docs/scanner-twin.md#slices-and-pixels-below-a-millimetre) needs.
- `measured_head`: a real head as the object, from a T1-weighted volume: `head_from_t1w`, the shares of five tissues in a slice of any thickness, and `object_from_shares`.
- `play` takes a `Slab`: the layers are played one by one and averaged, with one noise and one converter. It refused it.
- `fat_spectrum.FAT_TRAIN`: fat that decays in two parts, as in the train of a fast spin echo; a `FatLine` can have its own `t2_ms`.
- `fast_spin_echo` reads a slice in `view_order="linear"` too, the order of clinical T2-weighted scans; it needed `partitions`. The default stays `radial`.
- `body_chest.chest_layers`: the chest of a connected body takes the nets of the aorta and of the arteries of the lungs, with their flow and diseases. `body_joints`: how two anatomies are made to meet.
- CUDA draws scenes with grids of their own in one launch (`patient.cu`), with rows that several of them share uploaded once.
- The record of a `tumour` and of a `haemorrhage` holds `midline_shift_mm`, as those of the other masses of a brain do.
- Anatomy `thorax`: a chest that is right as a volume, with ribs, sternum, two lungs over domed diaphragms, airways, a heart of four chambers and the great vessels, that breathes and
  beats; `lung_nodule`, `pleural_effusion`, `pneumonia`, `emphysema`, `lung_fibrosis`, `pulmonary_embolism` and `pericardial_effusion` ([docs](docs/patient-chest.md)).
- `aorta_anatomy`: the thoracic aorta with the arteries of its arch, the whole aorta and the arteries of the lungs as nets with published calibres and shares of the flow. `aorta_disease`:
  aneurysm, dissection, coarctation and a narrow or two-leaflet valve, in the maps and in the flow. `pulmonary_embolism`: a clot in the net and the perfusion behind it.
- Nets of vessels: calibres that taper (`Path(scale=)`), a beat that arrives later along the vessel (`PulseWave`), a flap with tears that cost pressure (`Flap`), and for `with_exchange` the jet
  of a valve (`ValveJet`) and the helix of an arch (`ArchHelix`). A net without them keeps its bits.
- An abdomen and a pelvis as true volumes: `details=("true_shape",)` for `abdomen` and `prostate`, and the new anatomy `female_pelvis`. Organs begin, end, bend and join, with volumes near published means;
  ribs, hip bones, ducts and vessels are drawn. Without the detail an abdomen and a prostate keep their bits.
- New diseases: `liver_metastases`, `haemangioma`, `cirrhosis`, `splenomegaly`, `gallstones`, `pancreatic_cancer`, `renal_cyst`, `renal_cancer`, `hydronephrosis` and `polycystic_kidneys` in an abdomen,
  `benign_hyperplasia` in a prostate, `fibroid`, `ovarian_cyst` and `endometrial_cancer` in a female pelvis. Pairs that have no meaning are refused by name.
- `body_perfusion`: uptake of contrast agent, perfusion fraction and blood flow of the organs and lesions of an abdomen and a pelvis. The lesions are in the default tables of `tissue_micro` and `tissue_flow`.
- A line of a patient is drawn from the solids that reach it alone: 9 ms instead of 21 for an abdomen of 352 x 352 cells on one CPU core, with the same bits.
- Scanner effects, all off by default ([docs](docs/scanner-twin.md)): `ScannerCondition(receive_band=, interference=, echo=)` for coloured noise and a shaded readout, tones, mains harmonics
  and spikes, an echo beside the centre of k-space and a random phase per scan or repeat; `ScannerErrors.gradient_scale_error`; `scanner_session` for the field and the gradient
  gain from scan to scan. `scan`, `play`, `play_volume` and `scan_volume` serve them.
- `scan` serves `field_drift`, which it refused.
- `HalbachMagnet(shim=PassiveShim())` and the preset `SHIMMED_HEAD`, `snr_presets` (`snr0` of four scanners) and `sphere_fields` (B1 and loops of a water sphere, whose rim keeps its signal).
- `PulseqSeq.scaled` and `sequence_periods(full=True)` in the native module.
- `phosphorus.BODY_3T`: muscle, liver and heart at 3 T, the highest field at which a body is drawn; the field of the maps chooses. At 7 T nothing changes.
- `patient_b0`, `patient_b0_spread` and `volume_b0` take `b0=`, the direction of the static field, for an open or upright magnet (`field_direction`). The default keeps its bits.
- `tissue_ops.opened`: the cells of the room that `displace` opens.

### Fixed

- `play` by cells on CUDA no longer slows down out of proportion on large matrices: 12.4 s to 1.1 s for a hip of 416 squared, 55 s to 2.4 s at 512 (4 coils, a P100). Its lines go through the cells in
  shares. The samples of these scans keep their bits; the shares may move others in the last bits (tested to `5e-7` of the largest).
- `vessel_flow` of a net of vessels follows its blood in one kernel, on CPU and CUDA, and the lumen of a net is made once for its painting and its flow: 1.3 s to 0.16 s for both nets of a chest
  on a P100, 3.2 s to 0.5 s on 2 CPU cores.
- `net_volume.erase` searches the nearest tissue among the cells beside blood, in the whole layer. It looked in a box around the cells and, deep in a wide vessel, could take tissue farther away than the nearest.
- Pixels below 0.25 mm and slices below 1 mm: the gradients between a pulse and its readout were held to 1.5 ms (an inversion's spoiler to 2 ms), so `gradient_echo`, `radial`, `dixon`, `steam`, `spiral`, the
  echo-planar and other families refused them at every `te_ms`. They now last as long as their moments need, and so do the blips of a train. Files that could be written before keep every byte.
- `fat_spectrum.play_lines` and `sodium.acquire_sodium` serve a scanner with `noise_covariance`, `coil_coupling`, `receive_band`, `interference` or `echo`, which they refused.
- `lung_xenon.acquire_xenon`: the interference of the scanner was in the dissolved image twice, once for each pool, and its `digitiser` was left out without a word. Scans without either keep their bits.
- `play` by cells on a CPU sums cells side by side: 1.8 to 2.7 times as fast as before on a processor with AVX2, with the same samples to the bit.
- A gradient echo, spin echo or radial line whose echo time is too short is refused with the least `te_ms` that plays.
- `vessel_flow` follows blood on CUDA without waiting for the device at every step.
- `vessel_flow` no longer refuses a slab with the heart valve in it for a trace of blood that leaves and comes back beside the mouth of an artery.
- `net_volume.erase` serves a few cells that have only blood near them, as a small clot in a wide artery; it raised `IndexError`.
- `noddi`, `kurtosis` and `fibre_response` decompose their tensors in parts of 16384: the solver of some GPUs fails on a larger batch.
- Docs: what a `Balloon` alone leaves after activity, 0.05 percent of the peak after a block and up to 1.3 percent after a short event.

### Tests
- Every patient of the twin is validated in CI: organ sizes and places, lesions, and the T2 that a scan reads back
  (`tests/test_validate_*.py`), small pictures that are compared (`tests/test_patient_sheets.py`), and large ones to look at
  (`ci/patient_sheets.py`, the artifact `patient-sheets` of a run). The test shards are filled by measured time.
- `patient_twin`: a new anatomy `hip` (coronal, with its static field for `patient_b0` and `with_implant`), the detail `true_shape` for a brain, a lumbar spine and a neck, and 20 further diseases: `meningioma`, `subdural_haematoma`, `hydrocephalus`,
  `abscess`, `metastases`, `cavernoma`, `epilepsy_sclerosis`, `vertebral_fracture`, `vertebral_metastasis`, `modic_change`, `spinal_stenosis`, `spondylolisthesis`, `thyroid_nodule`, `lymph_node`,
  `cord_lesion`, `avascular_necrosis`, `osteoarthritis` (hip, knee), `labral_tear` (hip, shoulder), `marrow_oedema` and `effusion`. `contrast_agent` serves the brain lesions that enhance.
  Patients of before keep their bits. `late_lesions` holds perfusion and uptake of the new lesions.

## [0.1.2]

- Fixed: a volume scan refused the flow of `csf_slab`, because its cells are not blood. Both methods scan it now.
- Fixed: `phosphorus.PulseAcquire` sampled at 2000 Hz by default, so ATP-beta, 1948 Hz from PCr at 7 T, folded to the other side of the spectrum. The default is 6000 Hz now:
  **phosphorus decays without a `bandwidth_hz` change** (their samples lie closer). `spectroscopy` refuses any line outside its bandwidth by name, for protons too.
- `nuclei`: carbon-13, xenon-129, fluorine-19 and deuterium.
- `Press(macromolecules=True)` (`macromolecules`), GABA by MEGA-PRESS with its fit (`edited_spectra`), metabolites of breast, shoulder, spine, neck and fetus (`body_metabolites`; muscle was
  refused before), and phosphorus of muscle, liver and heart at 7 T (`phosphorus.BODY`). The default spectra of a brain keep their bits.
- Elastography forward: `elastic_wave` (a shear wave through the moduli of `tissue_stiffness`, its scan and its stiffness map) and `many_fields.play_factors`, which plays scans that differ by a
  factor per cell at once.
- Heating: `tissue_heating` (Pennes' equation, thermal dose, damage, and the maps of heated tissue) and `ablation` (a needle, its thermometry and its temperature map).
- `hyperpolarised_carbon`: pyruvate that is used up and turns into lactate, and `fit_kpl`.
- Lungs: gas exchange by xenon-129 (`lung_xenon`), ventilation from protons (`lung_ventilation`), regions that work less well (`lung_regions`).
- `deuterium` (spectra after labelled glucose, 7 T) and `fluorine` (labelled cells counted against a tube).
- `eeg_fmri`: EEG of the task of a functional series, with gradient and pulse artefacts, their removal and the rhythm that is left.
- `rodent`: brain and trunk of a mouse or a rat at 7 to 11.75 T, with T1 and T2 from spin echoes.
- `sequence_encoding.cartesian`: samples to a full Cartesian k-space by their place, whatever order the lines are played in; what does not fill the grid is refused by name. The new branches use it.
- `slice_layout`: one check of the maps for `sodium` and the new nuclei, and one lookup of slices, heights and cell positions. `Nucleus.pool` and `Nucleus.polarised_share`.
- Fixed: a gated `Heartbeat` counted every readout of a train as a shot of its own, so the heart, its blood and the breath moved on within one train.
  **Gated scans with several readouts per excitation change** (`heart_state`, `real_times` and what plays with them); others keep their bits.
- `play` and `play_volume` take `physics=SpinPhysics(...)` for any sequence ([docs](docs/spin-physics.md)): magnetisation transfer and CEST, compartments with diffusion
  tensors, exchange, dispersion and relaxation times of their own, IVIM, labelled blood, blood followed through every pulse, and motion within a
  readout and out of the slice. Without it every play keeps its bits. Maps with a `diffusion` tensor, which `play` refused, are played with it.
- `scan_volume` of a fast spin echo takes rigid motion between its trains, gradient delays and eddy currents (`scanner_echo_lines`), which it refused.
- Fixed: the closed form of a fast spin echo gave the wrong sign to magnetisation that a refocusing pulse makes transverse and a later one stores again, so the
  signal before the next excitation was off. **`scan_volume` of a train changes where a refocusing pulse is not 180
  degrees, by its angle or by B1**: at a TR of a third of T1 by 2 % for 90 degrees, and by 4 to 14 % where B1 is 0.8. It is nearer to `play_volume` in each case; 180 degrees with an even B1 of 1
  keep their bits.
- Fixed: hard pulses, the default of `play` and `play_volume`, took the phases of RF pulses and of the receiver with the opposite sign to that of a precessing
  proton; full pulses had it right. **Every play with RF spoiling changes** (`gradient_echo`, `phase_contrast`, `radial` and `spiral` as they are written by default): one
  tissue in one field keeps its magnitude at the centre of a line and takes another phase, but tissues and lines of different phases add up differently. Measured on a head of 64 x 64 at 1.5 T
  with patient B0, flip 10 to 60 degrees, TR 10 and 60 ms, TE 4 ms, as rms over the scan and as the largest change over the peak: in the steady state image magnitudes move by
  0.6 to 3.4 % rms and up to 10 %, k-space magnitudes by 1.1 to 10.3 % rms and up to 8 %. Before it they move far more: with 4 dummies images by up to 42 % rms and 79 % (flip 60, TR 10 ms), k-space by
  up to 36 % rms (flip 25, TR 10 ms), and 100 dummies of 10 ms are still 33 % rms off at flip 60. **Scans whose phases do not step from line to line keep their magnitudes bit for bit** (spin echo, fast spin echo, inversion recovery, echo planar, balanced, no RF spoiling);
  numbers that are zero but for rounding may differ in it. The `fingerprint` of a frozen contrast changes with the phases of its sequence.
- `sequence_library` writes MPRAGE and MP2RAGE (`mprage`, `mp2rage`), Dixon with two or three echoes (`dixon`), diffusion-weighted echo planar and stimulated echoes
  (`diffusion_echo_planar`, `steam`), half-pulse ultrashort and zero echo time (`ultrashort_echo`, `zero_echo`), fingerprinting trains (`fingerprinting`), pseudo-continuous,
  vessel-encoded and velocity-selective labelling (`*_labelling`), late gadolinium and MOLLI (`late_gadolinium`, `molli`) and several slices of echo planar (`multislice_echo_planar`).
- Options of the sequence writers, off by default: `partial_fourier`, `acceleration` and `acs_lines` of the Cartesian families, `bands` and `caipi_shift` of the multislice ones,
  `edge_undersampling` of `spiral`. The files of the older families keep their bytes.
- `sequence_encoding.played_images` sorts the readouts by a label of the file, `encode(orders=)` follows a stimulated echo, and `sequence_pathway.pathway` any coherence pathway.
- `sequence_limits`: `sequence_report` estimates nerve stimulation and RF exposure of any file, and `write_sequence(limits=SequenceLimits(...))` refuses one beyond them.
  Research estimates, not a safety check.
- `vial_phantom` (a phantom of round vials with your values) and `compare_noise`, `compare_image`, `compare_geometry`, `compare_table`:
  the same figures of a real scan and of its simulation, and one table per scanner of what agrees, what is off and what was not tested. See `docs/scan-comparison.md`.
- `full_pulses.FullPulses`, given as `pulses=` to `play` and `play_volume`: RF pulses played from their samples at the field, B1 and
  place of every cell. Serves frequency offsets of pulses and readouts, multiband, adiabatic pulses, any gradient under a pulse, several transmit
  channels (`TransmitArray`), cross-talk between slices and distortion across the slice. Without it every play keeps its bits.
- `rf_design.adiabatic_pulse` and `caipi_phases`; `multiband` takes one phase per band. The sequence writers take `excitation`, `refocusing`,
  `inversion`, `slice_offset_mm` and `read_offset_mm`, and `multislice_gradient_echo` and `multislice_spin_echo` are new families.
- Fixed: the severity of a `tumour` moved its centre. The place now has room for the largest one. **Tumours whose first place was near the skull
  move**; the others keep their bits.
- Fixed: `hypertrophic_cardiomyopathy` ejected less than a healthy heart (0.59 to 0.63); it is 0.67 to 0.73 now. **Every such heart changes.**
- Fixed: `flow_import.place_flow` ran for minutes on a field in wrong units; a speed above `FASTEST_CM_S` (1000 cm/s) is refused.
- Pathologies `haemorrhage` (five stages, oedema, mass effect) and `white_matter_disease`, three patterns of `dementia` (`stage`), and an `infarct` in a dilated heart.
- `course(also=[CourseDisease(...)])`: several diseases in one course. `course(options=StrokeCourse(...))`: a reopened artery, territories and
  a ventricle that widens. Course kind `white_matter_disease`; `dementia_course`: a dementia over the years.
- `insert_haemorrhage(mass_effect=True)`. `csf_slab`: moving CSF of a slab, a fourth ventricle and breathing (`CsfBreath`).
- `cine_navigator.navigated`: a gated scan that reads while the breath is out.
  `Veins(spin_echo=)`: draining veins in a spin echo; `Veins(vessels=)`: painted vessels as the veins of the regions near them.
- `vessel_separation.with_exchange`: separation behind a fork (`Separation`), the jet through the neck of an aneurysm (`NeckJet`) and blood that turns in it (`vessel_vortex.SacVortex`), reduced
  models that keep the flow through every section.
- `interaction="combined"` for a spine: the herniation of a degenerated disc loses T2 as its nucleus.
- Docs: the post-stimulus undershoot of a `Balloon` comes from the flow of the `HRF`; the balloon alone gives nearly none.
- Fixed: the simulated skulls held a third more than those of the study they cite, since they reached 92 mm above the reference slice; it is 72.1 mm now and a skull holds
  1503 ml in men and 1326 ml in women. **Every brain changes but for its reference slice**, which keeps its bits; the paths of
  the cerebral vessels move with the height of the head.
- Fixed: the hippocampi of `details=("hippocampus",)` and of `dementia` lay 24 to 39 mm below the reference slice, where no `slice_index` reached. They lie at 21 mm now, and `slice_index` goes as
  far as a volume with details that lie outside -2 to 2. **Volumes with them change**; `brain_iron` follows the lower head.
- `demographics.Demographics` takes children from birth on (a head by the WHO growth standards, T1 and T2 that mature), the rise of T1 and T2 after 60 as an option (`ageing=`), and gives hearts of 20 to 70
  years and prostates their size. `PatientSpec(tissue_scale=...)` puts your own factors on tissue values.
  `demographics.sizes_of` is gone: `demographics.options_of(spec)` returns all that an age hands the renderer, the sizes among them, and `Demographics.sizes()` has a fourth number, for what lies in a child's brain.
- Details `atria`, `valves` and `coronary_arteries` of a heart and `fetal_organs` of a fetus.
- `PatientSpec(lungs=LungBreath(...))`: the density of the lungs falls as they fill.
- `connected_body`: one body from pelvis to head in one frame, in axial, coronal and sagittal planes, built from the single anatomies.
- `published_values`: ADC of the placenta and of fetal white matter.
- Fixed: `scanner_twin.object_coils`, and every play that draws coils from `coil_seed`, returned non-finite or misplaced maps for a matrix that is not
  the object grid over one whole oversampling, such as one larger than the grid. It raises now.
- `ScannerCondition(noise_covariance=, coil_coupling=)`: noise that is correlated between the coils and coils that see each other, in `scan`, `play`, `play_volume`
  and `scan_volume` (`reception`). `snr_exponent=` lets the SNR rise faster than the field above 3 T. All are off by default.
- `ScannerErrors(eddy_cross=, eddy_b0=, field_drift=)`: eddy currents from one gradient axis on another and in the static field, and a
  drift of the static field, in `scan_volume` (`scanner_line_terms`).
- `Digitiser(gain="per_coil", coil_gain=, cubic=, clock_jitter_ps=)`: a gain per coil, a nonlinear converter and an unsteady clock.
- `halbach_magnet`: the field map of a Halbach magnet and its change with temperature. `solver_maps`: coil maps of an electromagnetic
  solver from a checked file. `prescan`: shims up to the second order, flip-angle and gain calibration, each with its own error.
- `demographics.Demographics(age, sex)`: the size of the head, brain and ventricles of an adult of 21 to 85 years
  (`PatientSpec(demographics=...)`) and the filling of the heart at that age. Without it every patient keeps its bits.
- Functional series: `functional_series(balloon=Balloon(...))` makes the fall of R2* follow blood flow, volume and
  deoxyhaemoglobin, with the effect of flow on T1; `family="spin_echo_planar"` (new in `sequence_library`) gives spin-echo BOLD, and
  `functional_echoes.multi_echo_series` several echoes. The default series keeps its bits.
- `csf_flow`: cerebrospinal fluid that moves to and fro with the heartbeat (`csf_velocity`), and the aqueduct of a brain
  (`add_aqueduct`), for phase contrast and any play of one slice.
- `perfusion_kinetics.asl_series`: pulsed and pseudo-continuous ASL at several delays with a transit time per tissue (general kinetic
  model). `first_pass.first_pass`: a contrast bolus through the brain with an arterial input, residue functions and optional
  leakage, as a series of objects for any sequence. Both return the true maps of flow, volume and times.
- `fat_spectrum`: fat with the six lines of its spectrum, for `scan` (`fat_lines`) and for `play` and `play_volume` (`play_lines`).
  A `FatPulse` acts on each line, so the fat beside water survives it. Without a call fat stays one line.
- Changed: `add_aortic_branches` has coeliac and superior mesenteric arteries, and its side branches have flatter waveforms of their own, from
  measured resistive indices. The peak speed in the renal arteries is 141 cm/s instead of 340 (measured: 49 to 150) and their flow
  450 ml/min each instead of 830. **Scans of `add_aortic_branches` change**; other nets keep their bits.
- `VesselNet(waves=)` gives the free ends of a net waveforms of their own; the flow adds up at every fork in every frame.
- `flow_import`: a velocity field of the user's, from a flow simulation or a 4-D flow scan, in the layers of a patient, with its divergence reported.
- `vessel_flow(swirl=Swirl(vessel, share))`: helical flow without divergence, off by default.
- `nuclei` and `sodium`: sodium-23 images of a patient through `scan` and `play`, with its concentration and two T2 per tissue; the gyromagnetic ratio has one owner per
  language. Scans of protons keep their bits.
- `spectroscopy`, `metabolites`, `spin_systems`: PRESS spectra of one voxel or an image, with J coupling, residual water, scalp fat and the field of the patient; `phosphorus`: 31P spectra of the brain at 7 T.
- `t1rho`: spin-lock contrast in closed form with errors of B0 and B1+.
- `published_values`: measured T1, T2, density and ADC in the place of assumptions with `with_published(maps)`, and published tables for `ivim`, `asl_pair(cbf=)`, `uptake(permeability=)` and
  `diffusion_tensor(anisotropy=)`. Defaults keep their bits.
- Fixed: a tumour that the maps hold shrank for two weeks in an untreated `course`, and small ones lost their necrotic core, since
  the course started from a density with a step at the edge. It starts now from one that agrees with the labels, and no
  compartment recedes unless a treatment kills it. **Every course of a held tumour changes**; one from a seed keeps its bits
  without radiotherapy.
- Changed: tissue killed by radiotherapy is cleared with a time constant of 60 days (`Radiotherapy(clearance_days=)`, an assumption)
  and looks necrotic meanwhile; before, 6 % of a tumour or less was left at the end of the treatment. 0 clears it at once.
- Changed: the infarct of a `course` grows and swells in the first days and contracts afterwards, by the measured volumes of
  Gaudinski 2008, and CSF takes the room; its size was constant. **Every stroke course changes** after its first moment.
- Fixed: a `course` of multiple sclerosis had no new lesion after a year. They come at 3 to 8 a year now for as long as it runs. The first year
  keeps its bits.
- Haemorrhage as a lesion (`haemorrhage.insert_haemorrhage`, `insert_microbleeds`), as a `course` and as bleeding into an infarct or a tumour
  (`Bleeding`); calcification (`insert_lesion(kind="calcification")`); the iron of the deep nuclei (`brain_iron.with_iron`).
  `with_r2_prime` gives them their T2* and `tissue_susceptibility.carry_susceptibility` their field.
  A named nucleus keeps the perfusion, permeability, anisotropy and physiological noise of deep grey matter, and a functional series takes the T2* of its iron.
- `PatientSpec(interaction="combined")`: a tumour displaces the lesions of the other diseases and its oedema adds to them, where the later disease
  hides the earlier without it.
- The patient twin has five more anatomies: `breast` (with `breast_cancer`), `lumbar_spine` (with `disc_degeneration` and
  `disc_herniation`), `neck`, `shoulder` (with `cuff_tear`) and `fetus`, a pregnancy at 24 to 36 weeks; and
  `PatientSpec(details=("pancreas",))` draws the pancreas of an abdomen. On the CPU and CUDA, in slices and volumes, with field maps and
  T2*. Patients of the earlier anatomies keep their bits.
- `vessel_anatomy.add_carotid_bifurcations` puts forking carotid arteries into a neck; `carotid_net` takes `turn_deg`.
- `check_saturation(patient=)` refuses a disease whose lesion has no exchange values, as the scan does.
- Fixed: the crate did not compile on Rust 1.92, the oldest version it declares, so an install from source failed there. The
  wheels were not affected. CI checks that version now.
- Added: crossing fibres, kurtosis and restricted diffusion as pools of a voxel (`tissue_fibres`, `fibre_layout`,
  `restricted_diffusion`). `TissueMaps.diffusion` holds a diffusion tensor to a cell; `scan` weighs every line with its b-tensor, on the CPU
  and on CUDA, and `play` refuses it.
- Added: `PatientSpec.details`: sinuses, ears and a face, finer gyri, hippocampi, the ligaments of the knee, patellar cartilage and the pancreas.
- Added: the pathologies `dementia`, `hypertrophic_cardiomyopathy`, `dilated_cardiomyopathy`, `ligament_tear` and
  `meniscus_tear`; aneurysms and plaques in nets of vessels (`vessel_disease`).
- Added: metal implants (`implant_shapes`, `metal_implant`): the void, the dipole field, the loss within a voxel and an optional RF
  shielding. Distortion across the slice is not modelled.
- Added: `labelled_head.patient_from_labels` makes a patient of a labelled head volume that you supply, and `maps_b0` the field of its
  air. No atlas is shipped.

## [0.1.1]

- Fixed: the root-sum-of-squares coil maps (`csm_calibrated.estimate_smaps_calibrated(method="rss")`) were the central 28 pixels
  of the coil images stretched over the whole field of view, so each map had the wrong geometry: on a simulated head the coil
  vectors were off by 33 degrees (RMS). They are now the coil images of the central `acs_size` square of k-space under a Hann window,
  over their root sum of squares, on the grid of the image (1.3 degrees). **All maps of this method change**, on the CPU and on
  CUDA alike. `acs_size`, which had no effect on them, sets their resolution now. Grids narrower than 4 pixels are served.
- Fixed: the power-iteration coil maps (`csm.estimate_csm_power_iter`, `power_iter_maps` and
  `csm_calibrated.estimate_smaps_calibrated(method="power_iter")`) were the coil images over their RSS with a phase from a
  random start: `kernel_size` and `num_iter` had no effect on them but in the phase, which turned by whole circles around points
  inside the object. They are now what the name says, the largest eigenvector of the coil covariance averaged over
  `kernel_size` x `kernel_size` pixels (the adaptive combination of Walsh et al., Magn Reson Med 2000;43:682), with the phase
  against one virtual coil per slice. **All maps of this method change**, in every phase and in the coil weights; those of `espirit`, `rss` and files keep
  their bits. `seed` is gone from both functions and from `PowerIterMaps`, since nothing is random; `num_iter=0` is
  refused, and so are more than 128 coils on CUDA. `csm_power_start` and `rng::torch_normal`, which drew the start, are removed. With 16 coils the
  maps take three to six times as long as before, with 4 coils the same.
- Fixed: a surgery in a tumour `course` that finds no tissue of the density it removes (0.8; at the default growth, most tumours
  a year after their seed) did nothing in silence. It warns now, and `record["course"]["surgery"]` holds the area or volume that each surgery took out.
  The maps keep their bits.
- Fixed: `scan` of a `Slab` made of layers as `render_volume` gives them, each with its own `slice_mm`, had the noise of one thin
  layer (25 times too much for 25 layers of 1 mm), and a `course` on it took the wrong spacing. Both are refused now, with the
  way to make the slab. Volume scans take such layers as before.
- Fixed: the refusal of a sequence that leaves transverse magnetisation named `ideal_spoiling=True`, which `scan` does not have.
  A sequence read with `read_pulseq(..., ideal_spoiling=True)` is served by `scan` and `scan_volume` now, and the message says so.
- `object_from_labels` and `class_values` know the labels that the patient twin gives a tumour, its oedema, an MS lesion and the
  cerebellum with the brainstem, which were refused at every field.
- Changed: the middle cerebral arteries of the circle of Willis are 3.1 +- 0.4 mm wide (Rai 2013) instead of an assumed 2.8 +- 0.3, so
  their blood is 18 % slower. Scans of `add_circle_of_willis` change; other nets keep their bits.
- The record of a net has `systolic_cm_s`, the peak speed on the axis of every part. The patient guide compares them with
  measured ones: the renal arteries of `add_aortic_branches` are about 4 times too fast.
- Fixed: a volume scan of blood between moving walls (`vessel_flow(walls=)`) could be wrong for the fastest cells. The range of
  velocities that its fits hold for paired the speed of one cell with the direction of another, so the fits were used
  beyond it. Scans with moving walls change; all others keep their bits.
- Fixed: the flow of a net of vessels (`vessel_net.solve`) and the volume flow through the layers (`volume_flow_ml_s`)
  differed in their last digits from run to run on a GPU. They are the same to the bit now, and differ from before by the
  rounding of their sums.
- Fixed: TF32 and autocast of a training no longer reach the products of `spatial`, `cleanup`, `diffusion` and
  `elastography`. Unguarded, a position on 300 voxels per axis would have been off by up to 0.12 voxels (factors rounded
  as TF32 rounds them), in registration, warps and resampling with a displacement. The gradient of
  `resample_to(displacement=)`, `jacobian` and `curl` is guarded as well (`exact_gradient.exactly`). With both
  off every bit is the same.
- `ScannerErrors(fat_suppression=FatPulse(...))`: a fat pulse with a bandwidth, by the Bloch equations, that misses fat and takes water
  where the field is off. A number stays the ideal suppression, with the same bits, and the default stays none.
- Fixed: `torch.backends.cuda.matmul.allow_tf32` and autocast, as a training sets them, no longer reach the
  products of `method="tissues"` and `"shared"`, of the closed form of a volume and its flowing blood, of the running scan, the cine and its inflow, of the transform
  of straight lines and of the shim of a patient's field. From Ampere on, TF32 would have left them about three digits. With both off every bit is the same.
  What stays unguarded is listed in `tests/exact_products_allowlist.txt`, each with its reason.
- `patient_field.carry_b0` gives the maps the off-resonance that the tissue makes (`TissueMaps.b0_hz`), so that it moves with the patient in every scan;
  `ScannerCondition.b0_hz` stays with the scanner, as before. `patient_b0` and `volume_b0` return the parts of the tissue
  and the shim (`parts=True`) and keep one shim over a breath (`shim_phase=`). Scans that do not use them keep their bits.
- Fixed: the off-resonance map of a functional series stood still while the head moved through it, which made most of
  the noise of motion. It moves with the head now (`functional_series(field="head")`), and `field="scanner"` is the way
  back. Series with head motion and a map in `b0_hz` change; all others keep their bits.
- Changed: the breath and heart parts of `PhysiologicalNoise` have patterns 5 mm wide (`cycle_length_mm`) instead of 25,
  so that they average out over a region, as was measured. Series with `noise` change.
- `with_r2_prime` gives the tissues of a patient their R2' from measured T2* (brain, heart, liver, kidney, lung,
  spleen, muscle, cartilage, prostate), which `play`, `play_volume`, `scan`, `scan_volume`, the saturation scans
  and `functional_series` take. Off by default: scans of maps without it are the same to the bit.
- `HeadMotion(kind="returns")`: a head that wanders about its place instead of ever further away, with jerks that
  pass (`brief_rate`) or last (`jerk_rate`) and a spread between patients. `HeadMotion.published("adults")` and
  `("children")` give measured sizes. The random walk stays the default, with the same bits. `draw_poses` takes `tr_s`.
- `PhysiologicalNoise(ratio=)` takes the two ratios measured at 3 T by name (`functional_values.NOISE_RATIOS`). The
  default is unchanged.
- Flowing blood in a patient that takes few poses is summed pose by pose in the closed form of a volume, up to six times
  faster. The k-space differs from the sum line by line by at most 4e-7 of its norm.
- Flowing blood in a patient that moves, which was refused in volumes and slices: `ScannerErrors(motion=)` in the closed form and in the engine
  (`flow_pose`), and `scan_moving_volume(flow=)` for the breath.
- `acquire_volume_phase_contrast(views=)`: a volume cine gathered over real beats, regular or not, by retrospective
  gating (`gated_volume`); `beats_ms` was refused. Motion, concomitant fields and gradient delays take no more time in it
  than in an ideally gated scan; with eddy currents each heart phase has a tissue scan of its own.
- Fixed: eddy currents and gradient delays did not reach the first moment, so flowing blood decoded as if the gradients were played
  as written: with an eddy current of 5 % and 5 ms velocities came out 4 % too high. This changes every scan of slices and
  volumes with flowing blood and one of these errors; other scans keep their bits.
- `acquire_volume_phase_contrast(order=)`: eddy currents of encodings one after the other, as before, or in turn
  (`eddy_order`). `record` of a phase-contrast scan names `order` and `velocity_frame`.
- Fixed: a phase-contrast scan with a `Motion` of zeros crashed.
- `Vessel(shape="wave", wave=(...))`: a waveform of one's own over the beat. `acquire_phase_contrast(ideal_spoiling=True)`:
  nothing transverse left at an excitation of a slice, as in the closed form of a slab.
- Blood that turns round within the beat in the vessels of a volume, which was refused: the shape
  `triphasic` of a `Vessel` (`reversal_cm_s`) or a negative diastolic speed. Its excitation history follows
  the streamline back and forth and in and out of the slab (`VolumeFlow.onward_mm`). Flow in one direction
  keeps its bits. A `Vessel` with an unknown `shape` is refused; it was taken for a pulse.
- `vessel_flow(walls=Walls())`: arteries that widen with every beat by published strains, which `Walls(seed=)` draws for each patient, with the blood they take up, a
  volume flow that falls along the vessel by it, and an inflow history that follows the wall. The truth of
  a volume cine then has a phase axis; `PhaseContrast.volume_flow_ml_s` is the flow through each partition.
- Speeds that `vessel_flow` and `vessel_velocity` draw follow the stroke volume of a heart with a `HeartFunction`,
  but for the vessels of the brain, whose flow is held (`vessel_flow.AUTOREGULATED`).
- `turbulence.Turbulence` for `vessel_flow` and `vessel_velocity`: the velocity spread behind a stenosis, the signal it
  costs in slices and volumes, its truth in `PhaseContrast.spread_cm_s`, and the pressure drop over every stenosis.
- Vessels that branch and join: `vessel_net.VesselNet` (smooth lumen, conserved flow, loops, stenoses that narrow the
  lumen) in slices and volumes, with `vessel_anatomy.add_circle_of_willis`, `add_aortic_branches` and `carotid_net` from published
  calibres and shares that differ between patients by a seed. `vessel_anatomy.COARSEST_MM` and `coarsest_mm` give the
  coarsest cells that hold each net.
- The heart phases of a phase-contrast volume keep the inflow history for all their encodings.
- Flowing blood in the closed form of a volume is summed in tiles of cells at a few lines and samples
  (`flow_sum`), nine times faster. The k-space of a scan with flow differs from before by at most 5e-7 of its
  norm; scans with gradient errors or concomitant fields, and scans at rest, keep their bits.
- The sequences of the encodings of a phase contrast are written and read in a third of the time. A `tr_ms`
  that is too short for one is refused as such; the message named `venc_cm_s` and `te_ms`.
- The encodings of a phase-contrast volume share the readout of the tissue at rest
  (`scanner_at_rest.Encodings`).
- Flowing blood follows the real beats of an irregular rhythm: what passes in a systole is the stroke of its
  beat, and the inflow history runs over the beats before it.
- `PatientSpec(head_height_cv=...)` draws the height of a head, which was the same in every patient;
  `patient_twin.HEAD_HEIGHT_CV` is a published spread. Without it every render is the same to the bit.
- Trains of two or more shaped pulses are solved on CUDA as the power of one pulse: with seven lines, 5 pulses of
  100 ms are 4 times and 80 of 20 ms 17 times faster (V100, 64 x 64, 8 offsets: 1.05 s to 0.29 s, 4.2 s to 0.25 s),
  in 7 MiB instead of 259 at 128 x 128. **Results change in the last bit of a float32** (at most 1.2e-7); one
  shaped pulse, block pulses and the CPU give the same bits.
  Two short pulses are slower: 2 of 10 ms at 128 x 128 take 0.91 s instead of 0.76 s with seven lines, 0.15 s
  instead of 0.06 s with none.
- Trains of block pulses (CEST) are solved 16 times faster on CUDA with seven lines (P100, 64 x 64, 8 offsets:
  1.34 s to 0.08 s) and in 2 MiB instead of 254, with the same bits. `asymmetry_check` has no `nearest` where white
  matter is not that of a table: `values=`, or pools made by hand.
- `HRF.published()`, `onset_s` and spreads of the response between patients and regions, the true response of
  each region in the record, and `random_events` for event-related designs. Defaults are unchanged.
- `FunctionalSpec(networks=...)`: default-mode, motor and visual regions that grow along the cortical ribbon,
  negative responses (`relative_amplitudes`), draining veins (`Veins`), networks that correlate
  (`Rest(between=...)`), and the truth of a series as `percent_change`, `correlation`, `vein_fraction`
  and `vein_courses`. Off by default, without change.
- Changed default: `functional_series` takes R2' from the measured T2* (`r2_prime="published"`): at 3 T cortex
  has a T2* of 60 ms, not 77, and 11 % less signal at TE 35 ms. `r2_prime="assumed"` gives the old values with
  the same bits; `True` is refused, and so is the default below 0.5 T and above 7 T.
- Changed default: `functional_series` plays all regions and head poses of a slice at once
  (`method="shared"`), more than ten times faster for a head that moves, with and without a B0 field. The series
  differs from that of `method="tissues"`, the default before, by the tolerance of its fit: 4e-5 of the
  largest sample, 0.001 in a percent change of 1.4 and 0.07 % of a tSNR without a field, 2e-4 of the
  largest sample with one.
- Node-local copies: a test that failed on file systems that reuse inodes at once is fixed, and `docs/readers.md`
  states which rewrites of a source or a copy go unseen. The library is unchanged.
- Fixed: a played sequence lost an eddy current that is slow against its TR whenever the lag came near 0 on a flat
  part, again in every repetition. A term is now dropped 14 time constants after the last change of the gradient, and the
  gradient is cut as finely as the terms that are left need. Scans with eddy currents change; without them every
  sample is the same to the bit.
- Irregular heart rhythm: `Heartbeat(beats_ms=, before=, strengths=)`, drawn by `rhythm_draws.draw_beats`
  (variable, ectopic beats with a compensatory pause, atrial fibrillation), and the R waves a scanner misses
  or invents (`triggers_s`, `draw_triggers`). `patient_motion.heart_state` is the one map from time to the
  heart. A constant rhythm is the same to the bit; an impossible `Heartbeat` is now refused when it is made.
  `draw_physiology` takes the ranges of the breath, the RR interval and the start of the beat.
- `PatientSpec(heart=HeartFunction(...))`: ejection fraction, size of the cavity and wall, and how the wall of an
  infarct moves (hypokinetic, akinetic, dyskinetic or by depth) and thins as a scar;
  `heart_function.ventricle_truth` gives masks, thickening, circumferential strain, volume and ejection
  fraction. `render_phases` and `render_slices` render many phases or slices in one launch. A beat may
  contract up to 1.5 times as much as a regular one. `heart_function.stroke_share`, the volume ejected over that
  in health, scales the speed `blood_outflow` draws. Without the option every render is the same to the bit.
- `scanner_states.play_states` plays many states of one slice, such as the phases of a heart, together: 36 in
  the time of two.
- `cine.acquire_cine` makes real-time, prospectively and retrospectively gated cines of a breathing patient with any
  rhythm, missed and false triggers included, with the time, beat and phase of every line and the true state
  of every frame. Its lines are in the steady state (`scanner_running.play_running`), or start up on request;
  concomitant fields and nonlinear gradients are in them, and eddy currents in RF-spoiled ones; balanced ones
  refuse those, and concomitant fields below 0.5 T with B0 across the bore. `record["order_error"]` says how far its
  lines are off because each remembers the one before, where that was measured. `method="stepped"` plays the
  lines of a balanced cine in their order, one rotation of every cell per pulse, and has both. `offset_mm` places the slice
  along z. Concomitant fields are those of the gradients with their eddy currents.
- `acquire_cine(..., inflow=True)`: blood that enters the slice of a cine is fresh. The volume of the ventricles moves it, and every
  parcel is followed pulse by pulse, balanced or spoiled, on the CPU and CUDA (`balanced_history`,
  `chamber_flow`, `cine_inflow`, `cine_pulses`). `play_running` takes `gains` of the cells. Off by default, with the same bits.
  Blood is spoiled as the file says, like the tissue: by the phase cycle of its pulses and its gradients, at their own times. It is
  ideally spoiled only in a file read with `ideal_spoiling=True` or without a phase cycle.
  A spoiler too weak to leave one coherence is refused, as 1.5 turns across the slice.
- Coherences that no sample sees are left out on the host: a cine of an RF-spoiled gradient echo of 200 frames at 128 takes
  0.3 s instead of 1.1 s on a V100. With maps of B0 and B1 the steady state is solved in blocks of cells: 0.5 GiB instead of 6.7 at 128,
  and 1.3 at 192, which did not fit in 16; same bits.
- Products of `play_running`, `play_cine` and `acquire_cine` in single precision are exact also where a training allows TF32.
- Changed: the right ventricle of a heart with a `HeartFunction` ejects the volume that the left one does, in every beat, with a published
  ejection fraction in health; before, it ejected 43 ml on average against 73 ml. `record["heart"]["right"]` has its
  volumes. A heart without the option is drawn as before.
- Changed default: a ventricle fills early and by its atrium (`heart_filling`), with the peak rates of 120 healthy adults, by age and sex
  on request; before, all filling was early and over at 0.60 of the beat. Volumes at end-diastole and end-systole and the ejection fraction are
  unchanged. In atrial fibrillation no atrium fills, so its beats eject 30 % less, and none does before an ectopic
  beat (`Heartbeat(kicks=)`). `Heartbeat(filling=Filling(0.25, 0.0))` is the curve before. A scan gated at
  0.7 of the beat now finds the heart 0.26 contracted and not at end-diastole: compare it with a render at
  `Physiology.reference()`.
- `functional_values`: published sizes of a functional experiment from 0.5 to 7 T with their sources, and the
  options that use them: `amplitude_per_s="published"`, `amplitude_spread`, `r2_prime="published"` and
  `Nuisance.published`. `PhysiologicalNoise` makes the temporal SNR saturate. Off by default, without change.
- Faster change of axis order (`kernels/math/permute_pack.rs`) for arrays of 2^18 elements and more, or 2^16
  of one- and two-byte elements: the reversal of a 176 x 256 x 256 volume from int16 to float32 took 66 ms
  and takes 16 ms, and that of 24 x 512 x 512 took 41 ms and takes 7 ms, on one thread of a shared 2.4 GHz
  Skylake node. The read of that first volume from NIfTI took 100 ms and takes 38 ms on a Broadwell node.
  The output is the same to the bit. Smaller arrays, and axes shorter than 32 elements, keep the loop
  they had.
- Changed: `dicom_series` items are (1, x, y, z) with the RAS affine of that array, the axes and frame
  of NIfTI items. The direction in which an axis runs is still that of the file, so a scan and its converted
  NIfTI can be mirrored; `reorient.canonical_tensor` makes them equal, and the plan
  table lists the Python step `CanonicalOrientation`, which applies it.
  They were (1, slice, row, column) beside an LPS affine of other axes, so results of runs on DICOM
  folders change.
- Changed: `quantitative` reads a DICOM folder as `dicom_series` does. Its maps and inputs from DICOM
  folders are (1, x, y, z), as those from NIfTI files, and no longer (1, slice, row, column), so earlier
  results through DICOM folders are not comparable. A folder of several volumes raises with their names,
  and one without positions is refused.
- `dicom_series` reads one slice at the cost of that slice, and one volume of a folder that holds
  several: `volume` and `target_volume` in the entry. Without a name such a folder raises with its names.
- Manifests of DICOM folders: profiles `dicom_folders`, `dicom_session_folders` and
  `dicom_split_folders`, one record per volume, with the new columns `volume` and `target_volume`, and
  nothing of the patient from a header. `manifest_build` takes `exclude_dirs`. See `docs/manifests.md`.
- Fixed: the profiles `nist_mrf` and `zenodo_7789414` gave every file its own subject, so a split could put
  one person on two sides. They are now scanned by volume with the person's folder as the subject, from
  `external/nist_mrf/MRF_invivo_anon` and `external/zenodo_7789414/extracted`. Manifests of these two
  datasets change and must be rebuilt, and splits drawn from the old ones are not by person.
- `read.list_dicom` also gives each volume's RAS `affine`, the `acquisition` values `write_dicom` takes, and
  one source `file`. `write.DICOM_IDENTITY` holds the keywords `write_dicom` copies from a source.
- `reader_cache_configure_memo` sets the budget of the metadata the readers keep per process.
- `read.dicom_files` lists the files a read of a DICOM folder opens; `staged_first_use` gives them in place
  of the folder.
- **Changed default:** the bound pool of deep grey matter has a ratio of 0.062 instead of the 0.050 of cortex
  (Hou 2024, 17 people at 3 T), with the spread of that paper. The MT ratio there rises by 5 points in a
  gradient-echo pair at 1.5 to 7 T, Z(+3.5 ppm) falls by 0.01 to 0.03, the asymmetry changes by 0.02 at 3 T and
  0.6 at 7 T. No other tissue changes.
- `tissue_pools(table="noe_liu_2013")`: the Overhauser pool of white matter at the size of a fit at 7 T, closer to
  the asymmetry measured there and farther from that at 3 T. The default table is unchanged. The docs now
  compare the asymmetry with 12 published values: it is off by 2 to 3 points at 3 T and 2 uT. The record of a
  CEST scan says it (`asymmetry_check`).
- `tissue_pools` serves knees, hearts, abdomens and prostates: bound pools of cartilage, meniscus, muscle,
  liver, spleen, kidney, myocardium, blood and prostate and their lesions, with paper, field and model of each,
  and spreads between patients. New solutes `hydroxyl` and `phosphocreatine`. `record["assumptions"]` names what
  was not measured, `measured=` refuses it. Brain values are the same to the bit. See `docs/saturation-twin.md`.
- `phase_contrast_volume.acquire_volume_phase_contrast`: phase contrast of a slab over the heart phases
  ("4-D flow"), with its truth; the `phase_contrast` family takes `partitions`.
- A 3-D gradient echo with partitions too thin for its 1.5 ms spoiler takes a longer one instead of being
  refused.
- `scan_volume` and `play_volume` take `flow=`: inflow and velocity phase of blood in a spoiled 3-D
  gradient echo, with the displacement along the readout. Fast spin echo volumes refuse flow. Scans without flow are the same to the bit.
- Vessels as tubes through a stack of layers: `vessel_volume.vessel_flow`, `paint_vessels` and
  `add_cerebral_paths`, with `Jet.centre_mm` and `length_mm` for a stenosis along the vessel.
- Flowing blood of one slice (`BloodFlow`, `VelocityField`, `acquire_phase_contrast`) is displaced along
  the readout by its velocity times the echo time: the first moment is taken at every sample, not at the
  middle one alone. Scans without flow, or without flow along x, are the same to the bit. Of the shipped
  vessels the middle cerebral arteries of `add_cerebral_vessels` change: at 80 cm/s they move by 2.8 mm
  at a TE of 3.5 ms and 4 mm at 5 ms. In a phase contrast at 2.3 mm and 5 ms the velocity decoded in their
  discs changes by 40 cm/s rms (at most 113), as most of the blood is imaged beside its disc. Blood that
  leaves the field of view along the readout gives no signal, in a volume too, instead of folding.
- `acquire_mt` and `acquire_cest` take `poses`, a shift and rotation of the head in the plane for each
  image, and return them as `motion`. Motion within an image is refused. See `docs/saturation-twin.md`.
- The saturation solver takes B0 and B1+ per image (`SaturationSpec(fields=...)`) and carries the
  magnetisation on, on the CPU and CUDA: what an image of an echo-planar series with `poses` leaves to the
  next is computed with the fields of its own pose. Scans without `poses` keep their bits.
- `tissue_pools(pool_cv=, pool_spatial_cv=, pool_length_mm=, seed=)`: ratios and rates of the exchanging
  pools that differ between patients and vary smoothly within a tissue, lesions included; `"table"`
  takes the spreads of `pool_table()`. Off by default, without change. See `docs/saturation-twin.md`.
- Fixed: `acquire_phase_contrast` gave scans of consecutive `noise_seed`s the same noise in different
  encodings or heart phases. The seed of each play is now derived, so scans with noise differ from before;
  noise-free ones do not.
- Changed: the head motion of a functional run (`functional_nuisance.draw_poses`) and the radius of a
  grown stroke (`patient_course.course`) no longer share random numbers with the patient of the next
  seed. The same seeds give other poses and other radii than before, from the same distributions.
- `vessel_flow.add_cerebral_vessels(maps, footprint="path")` draws the middle cerebral arteries along x in
  the slice instead of as discs, with the inflow of blood that has travelled in the slice
  (`VelocityField.along`), so that a phase contrast can decode their velocity. The default is unchanged.
- `read_pulseq` and `sequence_encoding.encode` take `ideal_spoiling=True`: a play of the sequence drops the
  transverse magnetisation left at each excitation, on the CPU and CUDA. A spin echo of short TR, which
  needed more than the 4096 states of the phase graph, can then be played. Off by default, and plays
  without it are unchanged. See `docs/scanner-twin.md`.
- Magnetisation transfer and CEST scans of the twin: `tissue_pools` (bound, amide, guanidinium, amine
  and Overhauser pools per tissue), `saturation_scan.acquire_mt` and `acquire_cest`, on the CPU and
  CUDA (`saturation:prepare`); `check_saturation` judges a configuration without a patient. Existing scans are unchanged. See `docs/saturation-twin.md`.
- DICOM writing: `save(folder, array, format="dicom", affine=...)` and `write.write_dicom` store a volume
  as a series of MR images, integers exactly and floats in 16 bits with a reported error bound. Patient and
  study come only from a `source` file the caller names. `write.to_dicom_axes` takes a NIfTI volume over.
- DICOM folders and files of several volumes (echoes, b-values and directions, inversion times, flip
  angles, time points, magnitude and phase, series): `read.list_dicom` names them, `load(folder, key=name)`
  reads one and `read.read_dicom_volumes` all. Siemens mosaics are cut into their slices.
- DICOM pixels compressed with RLE, JPEG lossless, JPEG-LS lossless and JPEG 2000 lossless are read.
- The minimum Rust version is 1.92 (was 1.89), which the new dependency `hayro-jpeg2000` needs.
- Sequence families `radial` (uniform or golden angle, optional half spokes) and `spiral`
  (time-optimal Archimedean interleaves), written with arbitrary gradient shapes. See
  `docs/scanner-twin.md`.
- `rf_design`: Shinnar-Le Roux pulses (small tip, excitation, inversion, refocusing; linear, minimum
  and maximum phase) and multiband sums with Schroeder phases. See `docs/rf-design.md`.
- `sequence_safety`: research estimates of nerve stimulation (SAFE with your hardware parameters;
  the IEC 60601-2-33 hyperbolic limit) and of relative RF energy (B1+rms). Not a safety check. See
  `docs/sequence-safety.md`.
- `spectramr_io.measures`: organ volume, surface area and extents from label maps, ventricular
  function and wall thickness by heart segment, and vessel flow from phase-contrast velocities.
  Research calculations, not clinical measurements. See `docs/measures.md`.
- `spectramr_io.fmri`: slice timing correction, a first-level GLM with AR(1) prewhitening, contrasts
  and FDR or Bonferroni thresholds, tSNR, framewise displacement, DVARS, percent signal change and
  seed correlation. CPU and CUDA. See `docs/fmri.md`.
- `spectramr_io.fmri`: head motion correction with its parameters, slice timing correction, a
  first-level GLM with AR(1) prewhitening, contrasts and FDR or Bonferroni thresholds, tSNR,
  framewise displacement, DVARS, percent signal change and seed correlation. CPU and CUDA. See `docs/fmri.md`.
- `read_nifti` attributes include `slice_start` and `slice_end`.
- Bruker ParaVision: `read_bruker` (`fid`, `rawdata.job0`) and `read_bruker_2dseq` (images with their
  slope, offset and LPS affine); `load` recognises the files and the experiment folder. No scanner raw
  file was available to test on. See `docs/vendor-raw.md`.
- Philips: `read_philips` (`.list`/`.data` raw exports) and `read_parrec` (PAR/REC images, V4 to V4.2). No
  raw export was available to test on; `.raw`/`.lab` files are refused.
- GE: `read_ge` reads P-files of header revisions 24 to 31 whose offsets are published; every other revision
  and ScanArchive is refused by name. No P-file was available to test on.
- Functional twin: BOLD task and resting-state experiments on the simulated brain
  (`functional_series`), with true activation maps, courses and design, nuisances and head motion;
  `functional_tissue.t2_prime_map` gives tissue an R2'. See `docs/functional-twin.md`.
- Patient twin: several diseases in one patient (`PatientSpec.also`, `patient_twin.Disease`,
  `disease_masks`). `course` and `with_tumour` refuse such maps.
- Patient twin: `PatientSpec.tissue_cv` sets the between-patient spread of T1, T2, PD and ADC (0.04
  when unset, unchanged); a spread that allows zero values or T2 above T1 is refused.
- CUDA buffers mapped by PyTorch's `expandable_segments` are no longer refused as overrunning their
  allocation.
- Plane specs accept `TargetScanner`, a torch step of the caller among the Python steps.
- `acquire_phase_contrast` and a `VelocityField` play the object at rest once and all factors of the
  moving cells in one play; the heart phases of a cine share both. Outputs are the same to the bit.
- The sequence engine on CUDA keeps amplitudes for the cells that hold something only, and spreads the
  routes of a period over threads. Outputs are the same to the bit.
- The sequence engine on CUDA sums the readouts by matrix products (cuBLAS `zgemm`). The samples of
  every play on CUDA move by up to 5e-7 of the largest one; plays on the CPU do not change.
- The sequence engine on CUDA follows cells of equal T1, T2, ADC and B1 once, unless the object moves or a
  nonlinear gradient or concomitant fields act. Outputs are the same to the bit.
- Phase contrast: the `phase_contrast` sequence family (`venc_cm_s`), a velocity per cell
  (`velocity_field.VelocityField`), vessel and chamber velocities of the patient twin (`vessel_flow`)
  and `phase_contrast.acquire_phase_contrast` / `reconstruct_velocity`. A too short gradient moment
  time now raises instead of dividing by zero.
- `blood_flow`: inflow and velocity phase of flowing blood (`TissueMaps.flow`), in `scan` and `play`.
- `ScannerCondition.b0_spread_hz`: signal loss from the change of the field across a voxel, in both
  engines; `patient_susceptibility.intravoxel_spread`, `patient_b0_spread` and `patient_b0(offset_mm=)`.
- `lesion_carry`: the rest position of the tissue at any breathing or heartbeat phase, to cut a lesion
  grown at rest into moving slices.
- `patient_volume.render_volume` takes `offset` (whole slices).
- `growth_step.advance_torch` steps a batch of stacks, `(batch, z, y, x)`.
- Fixed: a tabulated growth law (`GrowthLaw`) did not multiply the diffusivity through z, so a 3-D
  growth with a law differs from before (CPU and CUDA).
- A measured scan as the object of the scanner twin: `measured_object.object_from_image` (contrast
  frozen), `measured_labels.object_from_labels` (tissue classes, table or effective values), `measured_fit.fit_contrasts`
  (several contrasts) and `measured_noise`. `Contrast` has a `fast_spin_echo` family. `scan` and `play` refuse frozen-contrast maps with a
  sequence of another contrast. See `docs/measured-object.md`.
- `scanner_closed.scan_volume`: spoiled 3-D volumes in closed form, and `scan` with a slice profile.
  Faster slice profiles in the sequence engine. With the new options off, 8 of 18 reference cases
  differ from before by up to 1e-7 (max abs/max) in float32.
- `ScannerErrors.gradient_nonlinearity`: nonlinear gradient coils in `play` and `play_volume`.
- `play(readouts=...)` samples some readouts only, bit for bit those of the whole play; `play_moving`
  uses it.
- `scan_volume` takes scanner errors, rigid motion and concomitant fields of a gradient echo, and
  `lines=` as `play_volume` does. `nufft_3d`: a 3-D non-uniform Fourier transform on CPU and CUDA.
- `patient_motion.scan_moving_volume` and `patient_susceptibility.volume_b0`: breathing, heartbeat and
  the field of gas for a volume.
- `sequence_library`: `gradient_echo` takes `partitions` for a 3-D acquisition.
- `sequence_library`: `fast_spin_echo` takes `partitions`, `selective`, one `refocus_deg` per echo and
  `view_order` (`radial`, the default, or `linear` in ky; 3-D only).
  `scan_volume` serves CPMG echo trains in closed form (extended phase graph). `encode` finds the
  centre sample of a 3-D file over all three axes. New: `sequence_encoding.volume_kspace`.

- `play` and `play_volume` take `method="tissues"`: the phase graph once per tissue and a non-uniform
  transform over the cells, about 12 times faster for a patient of a few tissues with gradient errors and
  motion. The error of the fit behind the sum over the cells is checked in every occupied cell and reported
  as `Played.fit_error`, at most `1e-3` of the largest sample, or the play is refused; it is no bound on the
  whole play. `Played.merged` is what merged coherences leave. `docs/scanner-twin.md` states the
  differences from `"cells"`: up to `9e-4` at
  b = 1000 s/mm^2 and in single samples after a change of pose in a strong off-resonance. Eddy currents with
  unspoiled states (balanced SSFP, unspoiled gradient echo) have no reference at ordinary train lengths. The
  default, `"cells"`, no longer propagates states that no readout sees.
- Fixed: under a rotation of the object, `play` and `play_volume` took the response of a cell (the band of
  the cell grid, the sinc of the slice) at the wavevector of the sequence, and `scan_volume` at that of the
  scanner. It is now that in the object, with the poses a coherence was made in. Plays with a
  rotation differ from before: by up to `2e-2` of the largest sample in 2-D (3 degrees, TR 100 ms), and by
  `1.4e-1` in a 3-D gradient echo at TR 30 ms whose object nods by 6 degrees. Without one they are bit for
  bit those of before.
- `nufft_3d` interpolates about 8 times faster on CUDA, in another order of summation: its samples, and the
  closed-form volumes of `scan_volume` and `scan_moving_volume` under motion or gradient errors, differ
  from before by up to `1.8e-7` of the largest.

- `Played.merged` is set for `method="cells"` under a rotation too, where `dropped` now also counts the
  coherences a readout was too weak to see; `scan_moving_volume` keeps the largest `merged` and
  `fit_error` of its parts. A play whose amplitudes do not fit on the CUDA device is refused with its
  states, cells and GiB. `docs/scanner-twin.md` gives the error of the default `min_amplitude` for an
  object that turns, and the cost of a smaller one.
- `spectramr_io.spatial`: resampling onto any grid through a transform or a displacement, rigid and affine
  registration by mutual information, deformable registration (Demons), ITK transform files, mask tools in
  millimetres and skull stripping (BET's surface). CPU and CUDA. See `docs/spatial.md`.
- `spectramr_io.spatial`: deformable registration across contrasts and between people
  (`register_deformable(metric="local_correlation")`), `invert_displacement`, `to_template` (rigid, affine,
  deformable, both directions and quality measures), `transfer_labels`, `fuse_labels` and
  `region_statistics`. CPU and CUDA. No lesion handling; research use.
- Plane specs accept `RegisterToReference` and `BrainExtraction`, steps of the caller among the Python steps.
- The transform plan accepts nine more Python steps on volumes and series: bias field, Gibbs ringing,
  defacing, distortion, motion, slice timing, smoothing and template normalisation.
- `spectramr_io.cleanup`: N4 bias field correction (`n4`) and Gibbs ringing removal by subvoxel shifts
  (`unring`), CPU and CUDA. See `docs/cleanup.md`.
- `cleanup.deface` (geometric face removal), `cleanup.estimate_susceptibility` and `unwarp` (reversed
  phase-encode pair), and `cleanup.correct_diffusion` (affine per volume with b-vector rotation).

- The plan of a play is built 2 to 5 times faster, bit for bit as before: 60 ms instead of 224 to 305 for
  a spin echo of 128 lines at TR 487 ms. Counting excitations no longer samples every pulse, and threads that prepare different
  sequences no longer wait for each other.
- `acquire_phase_contrast` and `FunctionalProtocol.sequence` keep the last parsed files
  (`sequence_library.parsed_sequence`), and `flow_moments.echo_moments` its moments, so another scan of one
  protocol reads nothing anew and reuses its plan on CUDA. The pulses `echo_moments` returns hold
  `excitation` and `refocusing` only.
- `PhaseContrast.noise_std`: the noise level of every line, given without a `noise_seed` too.
- Solver rows `asl_cbf`, `asl_buxton`, `mtr`, `mtsat`, `wassr`, `cest_asym`, `cest_lorentzian` and
  `prf_temperature`, and `thermometry.correct_drift`. CPU and CUDA. See `docs/solvers.md`. The
  Levenberg-Marquardt engine now holds up to 8 parameters.
- `spectramr_io.elastography`: wave harmonic, curl and high-pass filters, direct Helmholtz inversion
  to the complex shear modulus. CPU and CUDA. See `docs/elastography.md`.
- `spectramr_io.diffusion.kurtosis`: diffusion kurtosis maps (MD, FA, MK, AK, RK). CPU and CUDA. See
  `docs/diffusion.md`.
- `spectramr_io.diffusion`: `fibre_response`, `csd` (constrained spherical deconvolution) and `peaks`.
  CPU and CUDA.
- `spectramr_io.diffusion`: deterministic (`track`) and probabilistic (`track_fod`) streamlines and
  `write_tck`. CPU and CUDA; the writer is host only.
- `spectramr_io.diffusion.noddi`: NODDI maps (intracellular fraction, orientation dispersion, free
  water). CPU and CUDA.
- `PulseqSequence.gradients`: the gradients of a `.seq` file as samples in T/m, for the stimulation
  estimates; `sequence_safety.sequence_rf_exposure`: B1+rms of all its pulses. See `docs/sequence-safety.md`.
- `mrd_stream`: the ISMRMRD (MRD) streaming session protocol, with a TCP server and client, decoding
  under length and time limits, and 2-D Cartesian gridding. No authentication or encryption; loopback
  unless `allow_remote=True`. Not tested against a scanner. See `docs/mrd-streaming.md`.
- `spectramr_io.fmri`: `smooth` (by FWHM, inside a mask), F contrasts, a mixed-effects group model
  (`fit_group`) and a sign-flip test with family-wise p values of voxels and clusters
  (`sign_flip_test`). CPU and CUDA. See `docs/fmri.md`.
- `spatial.mask_tools.components`: same labels, faster (18 times on sparse masks, about 2 on solid ones).
- A paired NIfTI or DICOM target keeps the affine of its own file. It was served with the input's when
  the two differed, so a pair on two grids passed as one and was registered from a wrong position.

## [0.1.0]

First release.

- Readers for npy/npz, NIfTI, DICOM, HDF5, ISMRMRD, TWIX, MAT, NRRD, MetaImage, GIPL, BART, PyTorch
  `.pt`, PNG and JPEG, and writers for the formats in `FORMATS_WRITE`.
- Loader stages: patch samplers, collation, prefetching and staging to the node.
- K-space masks, intensity normalization, coil maps and coil combination, simulated degradations.
- Iterative reconstructions, listed with their checks in `docs/solvers.md`.
- One Linux x86_64 wheel for CPython 3.12 and later. It carries the CUDA paths and also runs on a
  machine without a GPU.
