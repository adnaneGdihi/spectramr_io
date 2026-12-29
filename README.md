# spectramr_io

[![PyPI version](https://img.shields.io/pypi/v/spectramr-io.svg)](https://pypi.org/project/spectramr-io/)
[![Python](https://img.shields.io/pypi/pyversions/spectramr-io.svg)](https://pypi.org/project/spectramr-io/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25610808.svg)](https://doi.org/10.5281/zenodo.25610808)
[![CI](https://github.com/adnaneGdihi/spectramr_io/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/adnaneGdihi/spectramr_io/actions/workflows/ci.yml)
[![Ruff](https://img.shields.io/badge/lint-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Clippy](https://img.shields.io/badge/lint-clippy-000000.svg)](https://doc.rust-lang.org/clippy/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/adnaneGdihi/spectramr_io/blob/main/LICENSE)

Rust data-plane kernels for [spectramr](https://github.com/adnaneGdihi/spectramr): readers and
writers for MRI file formats, loader stages, samplers and degradation kernels, on CPU and CUDA,
exposed to Python through PyO3 (`abi3-py312`). Torch stays the numeric core; this project is the
host side that yields batches and writes artifacts. Nothing here sits inside the autograd graph.

![Volumes flow from storage through CPU threads and pinned memory to transforms, a patch queue and training on the GPU](https://raw.githubusercontent.com/adnaneGdihi/spectramr_io/main/docs/images/data_path.webp)

## Install

```bash
pip install spectramr-io      # Linux x86-64, Python 3.12 or newer; CUDA support is included
```

It works without spectramr: the [Python guide](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/python-guide.md) goes from reading a
file to a reconstruction and a training loop.

## Build from source

```bash
mise install rust@stable      # toolchain (once)
make setup                    # maturin into the active venv
make develop                  # build + install (portable x86-64-v2; AVX2/AVX-512 chosen at run time)
make test lint
make profile                  # every scenario in profile/   (DEVICE=cpu to opt out of the GPU)
```

`make help` lists every target. `make doctor` reports what this machine can build and run.

## Using it from Python

```python
import spectramr_io as sio

array, attrs = sio.load("scan.nii.gz")                # format from the suffix; a Volume(array, attrs)
sio.load("series_dir")                                # a directory is a DICOM series
sio.load("k.h5", format="ismrmrd", key="dataset")     # ISMRMRD shares the .h5 suffix: name it
sio.load("big.npy", selector=(slice(0, 8),))          # reads only those bytes
sio.load("a.npz", key="x")                            # key picks a member: npz array, HDF5 dataset, .mat variable
sio.load("series_dir", key="echo1")                   # one volume of a folder that holds several

sio.save("out.npy", array)
sio.save("out.nii.gz", array, affine=affine)          # nifti needs a 4x4 affine
sio.save("out.png", image_u8)                         # also .webp, .npz (a mapping of arrays)
sio.save("out_series", volume, format="dicom", affine=lps_affine)    # a new folder of MR images
```

`load` reads `FORMATS_READ` (npy/npz, NIfTI, DICOM, HDF5, ISMRMRD, MAT, NRRD, MetaImage, GIPL,
BART cfl, PyTorch pt, PNG, JPEG, TWIX, Bruker ParaVision,
Philips list/data and PAR/REC, GE P-files) and `save` writes `FORMATS_WRITE`. An unknown suffix, an
unknown format or a `key` on a format without members raises; nothing falls back. Options of one
format pass through (`sio.load(p, dtype="float32")` for NIfTI), and the per-format functions
(`sio.read_nifti`, ...) remain for anything beyond this layer.

## What it does

### Feeding the GPU

Reader threads decode volumes ahead of time. Coil combination, degradation, augmentation,
normalization and the patch queue run on the GPU. For one VAE-GAN training on a V100 this cut a
step from 300 ms to 110 ms; a training that the GPU already limits does not get faster.

![Training steps finished in the same nine seconds for four loader set-ups](https://raw.githubusercontent.com/adnaneGdihi/spectramr_io/main/docs/images/speedup.webp)

The file copy to the node and the training loop are driven by
[spectramr](https://github.com/adnaneGdihi/spectramr).

| Prefetching | Patch queue | Staging to the node |
|---|---|---|
| ![The next batch is copied while the GPU works](https://raw.githubusercontent.com/adnaneGdihi/spectramr_io/main/docs/images/prefetch.webp) | ![Patches of several subjects are mixed in every batch](https://raw.githubusercontent.com/adnaneGdihi/spectramr_io/main/docs/images/patch_queue.webp) | ![Files are copied while training already runs](https://raw.githubusercontent.com/adnaneGdihi/spectramr_io/main/docs/images/staging.webp) |

### MRI operations

| Coil maps and combination | Acceleration masks |
|---|---|
| ![Four coil images become one](https://raw.githubusercontent.com/adnaneGdihi/spectramr_io/main/docs/images/coils.webp) | ![Ten mask families at rising acceleration](https://raw.githubusercontent.com/adnaneGdihi/spectramr_io/main/docs/images/acceleration_masks.webp) |

| Iterative reconstruction | Radial sampling |
|---|---|
| ![Four solvers over their iterations](https://raw.githubusercontent.com/adnaneGdihi/spectramr_io/main/docs/images/reconstruction.webp) | ![An image sharpens with every spoke](https://raw.githubusercontent.com/adnaneGdihi/spectramr_io/main/docs/images/radial.webp) |

Simulated scanner artefacts, from none to severe:

![Thirty degradations at rising severity](https://raw.githubusercontent.com/adnaneGdihi/spectramr_io/main/docs/images/degradations.webp)

Scans: [M4Raw](https://doi.org/10.5281/zenodo.8056074) (Lyu et al.,
[Scientific Data 10, 264, 2023](https://doi.org/10.1038/s41597-023-02181-4)),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Repetitions were averaged, and the images
were combined, degraded and reconstructed with this library.

## Layout

`crates/spectramr_io/` the crate (`src/core/` pure Rust, `src/py/` the PyO3 layer) ·
`python/spectramr_io/` the Python package · `tests/` · `profile/` scenarios and benchmarks ·
`ci/` helpers for the workflows · `docs/` reference.

## Documentation

| Page | Covers |
|------|--------|
| [Python guide](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/python-guide.md) | using the package on its own: files, masks, reconstruction, training loops |
| [architecture](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/architecture.md) | the two layers, parity-only bindings, the rules the code follows |
| [readers](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/readers.md) | NIfTI, DICOM, HDF5, ISMRMRD, TWIX, npy/npz, MAT, BART, `.pt`, NRRD, MetaImage, the reader cache |
| [raw data of other vendors](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/vendor-raw.md) | Bruker ParaVision and Philips raw data and images, GE P-files |
| [writers](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/writers.md) | the file writers and their parity |
| [MRD streaming](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/mrd-streaming.md) | the Gadgetron/OpenRecon session protocol, server and client |
| [spatial](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/spatial.md) | resampling onto a grid, rigid, affine and deformable registration, mask tools and skull stripping on CPU and CUDA |
| [cleanup](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/cleanup.md) | N4 bias field correction, Gibbs ringing removal, defacing, susceptibility distortion and diffusion motion correction on CPU and CUDA |
| [solvers](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/solvers.md) | named reconstructions (CG-SENSE, L1-wavelet, ...) on CPU and CUDA, their metadata and checks |
| [kernels](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/kernels.md) | random streams, FFT, NUFFT, Toeplitz, selection, convolution, resampling |
| [masks, normalization, coils](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/masks-normalization-coils.md) | k-space masks, intensity normalization, coil operations |
| [degradations](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/degradations.md) | the Sim2Rank degradation table and its parity |
| [loader](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/loader.md) | patch samplers, project transforms, collate strategies |
| [datasets](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/datasets.md) | the dataset classes and the owner decisions |
| [manifests](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/manifests.md) | the records of a dataset, and training from DICOM folders |
| [planespec](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/planespec.md) | the plan specification |
| [MKL and CUDA](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/mkl-and-cuda.md) | the opt-in `mkl` and `cuda` features |
| [releasing](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/releasing.md) | the release steps: tag, Zenodo, PyPI |
| [CI](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/ci.md) | the checks of a pull request, security scans, Dependabot |
| [responsibility map](https://github.com/adnaneGdihi/spectramr_io/blob/main/docs/responsibility) | every source file mapped to a responsibility ID |

## Status

Some documented components are test API only (cargo feature `parity`) or not yet wired into the
production path; each page says which. The production wheel is built without `parity`.

## Citation and licence

[CITATION.cff](https://github.com/adnaneGdihi/spectramr_io/blob/main/CITATION.cff) holds the citation. The DOI
[10.5281/zenodo.25610808](https://doi.org/10.5281/zenodo.25610808) stands for all versions; each release also has its own. The code is under the
[Apache License 2.0](https://github.com/adnaneGdihi/spectramr_io/blob/main/LICENSE); [NOTICE](https://github.com/adnaneGdihi/spectramr_io/blob/main/NOTICE) lists the third-party code it contains.
This is research software, not a medical device.
