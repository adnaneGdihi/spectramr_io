# Architecture and rules

Layout: `crates/spectramr_io/` (abi3-py312) · `profile/` (scenarios + `_harness.py`, results in
gitignored `profile/results/`) · `tests/` · `Makefile`. The library has two layers:

- `src/core/`: pure Rust, no PyO3 or numpy types (`cargo test --no-default-features` builds and
  tests it alone). Every reader (NIfTI, DICOM, HDF5, npy/npz, PNG, MetaImage, NRRD) implements `reader::Reader`
  (`open(path, &Selector)`, `layout`, `attrs`, `read_into(&mut [u8])`) over the one
  `select::Selector` (a NumPy basic index plus a member key); NIfTI, NRRD, MetaImage and GIPL
  resolve it through `volume_gather.rs`. A wrong `out` dtype, shape or layout is a `ValueError`
  for every reader (`py/read.rs`). Byte swap lives in
  `convert.rs`, the stored-to-float kernel in `cast_kernel.rs` (its callers: `convert.rs`,
  `f32_decode.rs`, `nifti_float.rs`), the strided copy of a selection in `select.rs`.
- `src/py/` (cargo feature `python`, on by default): the PyO3 layer. `read.rs` converts the
  selector, releases the GIL and turns `Attrs` into a dict for every reader; each `read_*`
  function is a shim over it. `plane.rs::err` is the one map from `core::error::Error` to the
  Python exception.
- **Parity-only bindings** (cargo feature `parity`, off by default): bindings that only the tests
  call, absent from the production wheel (`make build`, `pip install .`). These are
  every binding of `py/coils.rs`, `coils_maps.rs`, `kernels_resample.rs`, `linalg_inv.rs`,
  every file of `py/masks/` except `poisson.rs`, `nufft.rs` and `request.rs` (those three are always built), `refusal.rs`, plus each registration marked
  `#[cfg(feature = "parity")]` in the other `py/` files. Several functions these docs document
  below are among them (the masks, coil, resample, select, norm, `fftc_*` and `stream_fill_*`
  bindings), so they are test API, not production API. The list is read from the source by
  `tests/architecture/test_parity_bindings_unreferenced.py::parity_bindings()`, which also fails
  when `src/spectramr`, `scripts/` or `profile/` names one. `make develop` builds with
  the feature; `NATIVE_PARITY=` builds the production export list.

## Rules the code follows

- **Vectorisation:** hot loops are `multiversion` functions (AVX-512 / AVX2 / baseline picked at run
  time). Verify in the binary with `make check-simd`; never ship `develop-native`.
- **Cache:** parallel work is split in 192 KiB chunks (in+out). That assumes a >=256 KiB L2 on the
  cluster CPUs, which has not been checked there; confirm with `lscpu` and resize `CHUNK` if not.
- **Zero copy:** torch allocates (pinned) memory; Rust fills it through `*_into` functions.
- **Uninitialised decode:** a reader that overrides `Reader::read_into_uninit` and sets
  `Reader::WRITES_EVERY_BYTE` (npy and BART `.cfl`, pread per run) gets a `numpy.empty` output and writes each byte
  once; every other reader gets `numpy.zeros` and `read_into`. A decoder never reads its output
  buffer. The `MaybeUninit` views are in `core/uninit.rs` and `py/read.rs::fill_new_uninit`;
  `as_uninit` and `as_bytes` are `unsafe`.
- **Threads:** every parallel kernel runs on scoped threads (`core/scoped_par.rs`), never a global
  rayon pool, which does not survive `fork` into a DataLoader worker. `set_num_threads` (else
  `RAYON_NUM_THREADS`, else all cores) fixes the count before the first parallel call; resizing raises. A
  forked child takes its own `RAYON_NUM_THREADS` over the parent's count, and may set a count again.
- **FFT, coil maps, losses:** stay in torch (cuFFT/cuBLAS/MKL, autograd). `fft2c` remains the one
  owner of the centering/normalisation semantics (non-negotiable 2).
