# Changelog

Versions follow [Semantic Versioning](https://semver.org/). A release tag needs a heading here.

## [Unreleased]

- `lesion_carry`: the rest position of the tissue at any breathing or heartbeat phase, to cut a lesion
  grown at rest into moving slices.
- `patient_volume.render_volume` takes `offset` (whole slices).
- `growth_step.advance_torch` steps a batch of stacks, `(batch, z, y, x)`.
- Fixed: a tabulated growth law (`GrowthLaw`) did not multiply the diffusivity through z, so a 3-D
  growth with a law differs from before (CPU and CUDA).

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

## [0.1.0]

First release.

- Readers for npy/npz, NIfTI, DICOM, HDF5, ISMRMRD, TWIX, MAT, NRRD, MetaImage, GIPL, BART, PyTorch
  `.pt`, PNG and JPEG, and writers for the formats in `FORMATS_WRITE`.
- Loader stages: patch samplers, collation, prefetching and staging to the node.
- K-space masks, intensity normalization, coil maps and coil combination, simulated degradations.
- Iterative reconstructions, listed with their checks in `docs/solvers.md`.
- One Linux x86_64 wheel for CPython 3.12 and later. It carries the CUDA paths and also runs on a
  machine without a GPU.
