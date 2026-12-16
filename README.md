# spectramr_io

Rust data-plane kernels for [spectramr](https://github.com/adnaneGdihi/spectramr): readers and
writers for MRI file formats, loader stages, samplers and degradation kernels, on CPU and CUDA,
exposed to Python through PyO3 (`abi3-py312`). Torch stays the numeric core; this project is the
host side that yields batches and writes artifacts. Nothing here sits inside the autograd graph.

## Build

```bash
mise install rust@stable      # toolchain (once)
make setup                    # maturin into the active venv
make develop                  # build + install (portable x86-64-v2; AVX2/AVX-512 chosen at run time)
make test lint
make profile                  # every scenario in profile/   (DEVICE=cpu to opt out of the GPU)
```

`make help` lists every target. `make doctor` reports what this machine can build and run.

## Layout

`crates/spectramr_io/` the crate (`src/core/` pure Rust, `src/py/` the PyO3 layer) ·
`python/spectramr_io/` the Python package · `tests/` · `profile/` scenarios and benchmarks ·
`ci/` helpers for the workflows · `docs/` reference.

## Documentation

| Page | Covers |
|------|--------|
| [architecture](docs/architecture.md) | the two layers, parity-only bindings, the rules the code follows |
| [readers](docs/readers.md) | NIfTI, DICOM, HDF5, ISMRMRD, TWIX, npy/npz, MAT, BART, `.pt`, NRRD, MetaImage, the reader cache |
| [writers](docs/writers.md) | the file writers and their parity |
| [kernels](docs/kernels.md) | random streams, FFT, NUFFT, Toeplitz, selection, convolution, resampling |
| [masks, normalization, coils](docs/masks-normalization-coils.md) | k-space masks, intensity normalization, coil operations |
| [degradations](docs/degradations.md) | the Sim2Rank degradation table and its parity |
| [loader](docs/loader.md) | patch samplers, project transforms, collate strategies |
| [datasets](docs/datasets.md) | the dataset classes and the owner decisions |
| [planespec](docs/planespec.md) | the plan specification |
| [MKL and CUDA](docs/mkl-and-cuda.md) | the opt-in `mkl` and `cuda` features |
| [figures](docs/figures.md) | masking, degradation, windows and resampling on a Shepp-Logan phantom |
| [responsibility map](docs/responsibility) | every source file mapped to a responsibility ID |

## Status

Some documented components are test API only (cargo feature `parity`) or not yet wired into the
production path; each page says which. The production wheel is built without `parity`.
