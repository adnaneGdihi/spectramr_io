# Changelog

Versions follow [Semantic Versioning](https://semver.org/). A release tag needs a heading here.

## [Unreleased]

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
- Magnetisation transfer and CEST scans of the twin: `tissue_pools` (bound, amide, guanidinium, amine
  and Overhauser pools per tissue), `saturation_scan.acquire_mt` and `acquire_cest`, on the CPU and
  CUDA (`saturation:prepare`); `check_saturation` judges a configuration without a patient. Existing scans are unchanged. See `docs/saturation-twin.md`.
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
  every play on CUDA move by up to 4e-7 of the largest one; plays on the CPU do not change.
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
- Plane specs accept `RegisterToReference` and `BrainExtraction`, steps of the caller among the Python steps.

- The plan of a play is built 2 to 5 times faster, bit for bit as before: 60 ms instead of 224 to 305 for
  a spin echo of 128 lines at TR 487 ms. Counting excitations no longer samples every pulse, and threads that prepare different
  sequences no longer wait for each other.
- `acquire_phase_contrast` and `FunctionalProtocol.sequence` keep the last parsed files
  (`sequence_library.parsed_sequence`), and `blood_flow.echo_moments` its moments, so another scan of one
  protocol reads nothing anew and reuses its plan on CUDA. The pulses `echo_moments` returns hold
  `excitation` and `refocusing` only.
- `PhaseContrast.noise_std`: the noise level of every line, given without a `noise_seed` too.

## [0.1.0]

First release.

- Readers for npy/npz, NIfTI, DICOM, HDF5, ISMRMRD, TWIX, MAT, NRRD, MetaImage, GIPL, BART, PyTorch
  `.pt`, PNG and JPEG, and writers for the formats in `FORMATS_WRITE`.
- Loader stages: patch samplers, collation, prefetching and staging to the node.
- K-space masks, intensity normalization, coil maps and coil combination, simulated degradations.
- Iterative reconstructions, listed with their checks in `docs/solvers.md`.
- One Linux x86_64 wheel for CPython 3.12 and later. It carries the CUDA paths and also runs on a
  machine without a GPU.
