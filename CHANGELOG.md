# Changelog

Versions follow [Semantic Versioning](https://semver.org/). A release tag needs a heading here.

## [0.1.0]

First release.

- Readers for npy/npz, NIfTI, DICOM, HDF5, ISMRMRD, TWIX, MAT, NRRD, MetaImage, GIPL, BART, PyTorch
  `.pt`, PNG and JPEG, and writers for the formats in `FORMATS_WRITE`.
- Loader stages: patch samplers, collation, prefetching and staging to the node.
- K-space masks, intensity normalization, coil maps and coil combination, simulated degradations.
- Iterative reconstructions, listed with their checks in `docs/solvers.md`.
- One Linux x86_64 wheel for CPython 3.12 and later. It carries the CUDA paths and also runs on a
  machine without a GPU.
