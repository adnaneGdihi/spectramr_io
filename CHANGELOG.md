# Changelog

Versions follow [Semantic Versioning](https://semver.org/). A release tag needs a heading here.

## [Unreleased]

- `blood_flow`: inflow and velocity phase of flowing blood (`TissueMaps.flow`), in `scan` and `play`.
- `ScannerCondition.b0_spread_hz`: signal loss from the change of the field across a voxel, in both
  engines; `patient_susceptibility.intravoxel_spread`, `patient_b0_spread` and `patient_b0(offset_mm=)`.
- `scanner_closed.scan_volume`: spoiled 3-D volumes in closed form, and `scan` with a slice profile.
  Faster slice profiles in the sequence engine. With the new options off, 8 of 18 reference cases
  differ from before by up to 1e-7 (max abs/max) in float32.
- `ScannerErrors.gradient_nonlinearity`: nonlinear gradient coils in `play` and `play_volume`.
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
