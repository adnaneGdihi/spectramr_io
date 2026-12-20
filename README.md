# native/ — Rust data-plane kernels (`spectramr_io`)

Torch stays the numeric core. This project is for the **host side**: loader manipulations that
yield batches, and the artifact/snapshot/log writers. Nothing here sits inside the autograd graph.

## Using it from Python

```python
import spectramr_io as sio

array, attrs = sio.load("scan.nii.gz")                # format from the suffix; a Volume(array, attrs)
sio.load("series_dir")                                # a directory is a DICOM series
sio.load("k.h5", format="ismrmrd", key="dataset")     # ISMRMRD shares the .h5 suffix: name it
sio.load("big.npy", selector=(slice(0, 8),))          # reads only those bytes
sio.load("a.npz", key="x")                            # key picks a member: npz array, HDF5 dataset, .mat variable

sio.save("out.npy", array)
sio.save("out.nii.gz", array, affine=affine)          # nifti needs a 4x4 affine
sio.save("out.png", image_u8)                         # also .webp, .npz (a mapping of arrays)
```

`load` reads `FORMATS_READ` (npy/npz, NIfTI, DICOM, HDF5, ISMRMRD, MAT, NRRD, MetaImage, GIPL,
BART cfl, PyTorch pt, PNG, JPEG, TWIX) and `save` writes `FORMATS_WRITE`. An unknown suffix, an
unknown format or a `key` on a format without members raises; nothing falls back. Options of one
format pass through (`sio.load(p, dtype="float32")` for NIfTI), and the per-format functions
(`sio.read_nifti`, ...) remain for anything beyond this layer.

```bash
mise install rust@stable      # toolchain (once)
make -C native setup          # maturin into the active venv
make -C native develop        # build + install (portable x86-64-v2, AVX2/AVX-512 chosen at run time)
make -C native test lint
make -C native profile        # every scenario in profile/   (DEVICE=cpu to opt out of the GPU)
make -C native scalene-loader_m4raw   # Scalene on one scenario (REPS=40 DEVICE=cpu): ranked Python/native/system split
```

Scenarios on the project's own classes: `loader_m4raw` (dataset, collate, loader on the M4Raw
phantom), `normalization_ops`, `writers_real` (checkpoint, `OutputWriter`, snapshot PNG). Scalene
starts only around the timed repetitions (`SPECTRAMR_SCALENE=1`), and `_scalene_top.py` drops the
constant `threading.py` row (~75%, idle threads) before ranking.

Layout: `crates/spectramr_io/` (abi3-py312) · `profile/` (scenarios + `_harness.py`, results in
gitignored `profile/results/`) · `tests/` · `Makefile`. The library has two layers:

- `src/core/`: pure Rust, no PyO3 or numpy types (`cargo test --no-default-features` builds and
  tests it alone). Every reader (NIfTI, DICOM, HDF5, npy/npz, PNG, MetaImage, NRRD) implements `reader::Reader`
  (`open(path, &Selector)`, `layout`, `attrs`, `read_into(&mut [u8])`) over the one
  `select::Selector` (a NumPy basic index plus a member key); byte swap and scaling live in
  `convert.rs`, the strided copy of a selection in `select.rs`.
- `src/py/` (cargo feature `python`, on by default): the PyO3 layer. `read.rs` converts the
  selector, releases the GIL, maps `core::error::Error` to the Python exception and turns `Attrs`
  into a dict for every reader; each `read_*` function is a shim over it.
- **Parity-only bindings** (cargo feature `parity`, off by default): bindings that only the tests
  call, absent from the production wheel (`make -C native build`, `pip install ./native`). These are
  every binding of `py/coils_ref.rs`, `kernels_resample.rs`, `linalg_inv.rs`,
  every file of `py/masks/` except `poisson.rs`, `nufft.rs` and `request.rs` (those three are always built), `refusal.rs`, plus each registration marked
  `#[cfg(feature = "parity")]` in the other `py/` files. Several functions this README documents
  below are among them (the select ranks, `fftc_*`, `permute_into` and `stream_fill_*`
  bindings), so they are test API, not production API. The norm, Gaussian / `correlate1d`,
  `flip_into`, `crop_into`, `unary_into` and shift bindings ship in the production wheel and are
  routed by device through `coverage.TENSOR_OPS` (`transform:*`, `norm:*`). The list is read from the source by
  `tests/architecture/test_parity_bindings_unreferenced.py::parity_bindings()`, which also fails
  when `src/spectramr`, `scripts/` or `profile/` names one. `make -C native develop` builds with
  the feature; `NATIVE_PARITY=` builds the production export list.

## Rules the code follows

- **Vectorisation:** hot loops are `multiversion` functions (AVX-512 / AVX2 / baseline picked at run
  time). Verify in the binary with `make -C native check-simd`; never ship `develop-native`.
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
  `RAYON_NUM_THREADS`, else all cores) fixes the count before the first parallel call; resizing raises.
- **FFT, coil maps, losses:** stay in torch (cuFFT/cuBLAS/MKL, autograd). `fft2c` remains the one
  owner of the centering/normalisation semantics (non-negotiable 2).

## Timestep masks (cold diffusion)

`spectramr_io.masks` (`timestep_masks`, `cascade`, `schedule_factors`; parity build) is the mask
generation of `KSpaceMaskGenerator.generate_batch_masks` and `_generate_batch_masks_dynamic`: a
family from `masks/family.rs` resolved along the ladder of `masks/schedule.rs` (the five
`acceleration_schedule`s, `acceleration_range`, the shrinking ACS of `min_center_fraction`) and batched
over `(timestep, draw index)` by `masks/timestep.rs`. A draw is a function of `(seed, index)` only, so
one index at rising timesteps nests, `cascade(..., nested_tolerance=)` is the owner's `enforce_nested`
(a running intersection, equal to `first_drop > t`), and `indices` are the dynamic path's per-sample
seeds. The result is a CPU tensor; `backend(device, op="timestep")` names the backend, a CUDA
device raises by name until M6 and any other device raises. The masks match the owners bitwise given their draws and in
distribution for the native ones. `q_sample`'s `x * mask` stays torch.

## Poisson-disc rep masks (wired behind a setting, default Python)

`poisson_masks[_into]` ports the per-item draw `_draw_poisson` (`data/rep_mask_patterns.py`),
and `poisson_disc[_into]` ports its core, `variable_density_poisson_disc`. Each call draws one batch,
runs scoped threads across the samples and writes one `(B, H, W)` bool buffer. Sample `b` uses Philox4x32-10
keyed by `(seed, first_index + b)`, so the output does not depend on the thread count. A batch of
one runs inline and never fixes the thread count. The contract and the points where this port differs
from Python are listed in `src/masks/poisson.rs`.

`SPECTRAMR_POISSON_MASK_BACKEND` selects the saturation, read once at import by
`infrastructure/physics/sampling/mask_generator/poisson_backend.py`: `python` (default, the oracle)
or `native_philox`. Selecting `native_philox` without the extension raises. Each backend owns its whole
draw (its record in `BACKENDS` of that module: radius, saturated set and trimmed mask): under
`native_philox` the radius comes from `poisson_radius` and the mask from `poisson_masks` with batch
1, seeded by one 63-bit draw from the caller's torch generator, so the saturation, the trim and the
top-up all run in Rust. Train and infer provenance stamp the backend, its RNG,
`equivalence_to_python: distribution-only` and `radius_and_trim: native`; a `native_philox` run
without that last key trimmed in torch and drew other masks. DataLoader workers set `RAYON_NUM_THREADS=1`
(`core/dataloader_workers.py`).

The masks match Python **in distribution only**, because the generator is Philox and not torch.
Selecting `native_philox` changes every Poisson rep mask a run draws. `tests/test_poisson.py` and
`tests/unit/infrastructure/physics/sampling/mask_generator/test_poisson.py` compare the count,
distance rule, density profile and achieved R over many seeds. The q-map is the only output that is
bitwise identical.

`profile/poisson_mask.py`, 256x256, R=4, one niced process on a shared i5-1145G7, median of 20
reps (masks/s): Python `_draw_poisson` 15.8; wired `_draw_poisson` on `native_philox` 380 (per item,
what a loader worker sees); Rust per-item calls 497; Rust batched by 8 1548, by 64 1749.
The loop stamps discs one at a time in a random order with scattered memory access, so it has no
`multiversion` SIMD variant.

## Reader cache (`data.caching.strategy`, default on for chunked compressed HDF5)

`core/read_cache.rs` keeps, per process, up to `ram_budget_mb` of decoded compressed blocks: filtered
HDF5 chunks a selection uses partly, and whole inflated `.nii.gz` streams.

Default (owner ruling 2026-12-06): with no `strategy` in the config the readers decide per file
from the dataset's layout, through the existing filter check of the chunk read
(`hdf5_data.rs`, `plan.filters`): a chunked and compressed HDF5 dataset is cached under 512 MiB
(`read_cache::DEFAULT_CHUNK_BUDGET`, the schema's `ram_budget_mb` default), while contiguous or
unfiltered HDF5, `.nii.gz` streams and compressed volume bodies stay uncached. An explicit setting
wins both ways: `strategy: none` configures 0 in every process (workers through `ReaderCacheInit`),
`ram` configures `ram_budget_mb` for every kind. The data provenance stamp `reader_cache` records
`strategy: auto`, `applied: per_file` and what each layout gets
(`data/readers/read_cache.py::apply_reader_cache`). Results are byte-identical with the cache on and
off (`native/tests/test_read_cache.py::test_the_default_caches_chunked_compressed_hdf5_only`). The
measurement behind it is the M4Raw matrix below: on column-chunked gzip files 3.9-4.1 items/s off
against 39-63 on (one thread), for 300-370 MiB more peak; contiguous files unchanged. Keys are the file's
identity from `fstat` (dev, inode, size, mtime, ctime), so a rewrite in place or a rename is read
again. A hit is a copy. It also holds the HDF5 open handles and owns fork safety for both. Each
DataLoader worker configures its own budget through `ReaderCacheInit` in its `worker_init_fn`, so the
bound is `(workers + 1) x ram_budget_mb`. Bitwise identical to the uncached read
(`tests/test_read_cache.py`).

`profile/read_cache.py`, one niced process on the i5-1145G7, median of 21, warm-up discarded (ms,
off / on):
- M4Raw column chunks (18, 4, 256, 1) gzip 4: warm slice 83.4 / 3.5 (24x); cold full 171.5 / 171.8;
  cold slice 83.4 / 95.0, because the chunks are allocated anew to be kept.
- Rechunked one-chunk-per-slice: not cached, since a slice uses its chunk whole; 1.0x.
- `.nii.gz` (256, 256, 96) int16: warm slice 33.1 / 0.013; warm full 32.9 / 1.25 (26x); cold full
  32.9 / 42.8 (+30%): the stream is inflated into the cache, then copied into a second buffer.
- Loader over the column file, epoch 2, slices/s: 1 worker 11.8 / 277; 4 workers 40 / 699. Each
  worker's peak RSS rises by its 36 MiB resident.
- With an 8 MiB budget under the 36 MiB working set, the scan evicts every chunk before reuse:
  no hits, 11.6 vs 12.0 slices/s, and the worker's peak RSS rises by 8 MiB, the budget.

## Deflated `.npz` members (`read_npy`, streamed)

`npz_stream.rs` decodes a deflated member forward into the output; a reversed selection visits its
runs in storage order with no run table. Measured on the i5-1145G7 with a `(256, 256, 96)` int16
member (12 MiB, `np.savez_compressed`), one niced process per call, a fresh child per rep: 11 reps
per back end, the first dropped, medians with IQR, peak RSS growth from `VmHWM` after a reset of the
high-water mark. Back ends: `np.load(p)[key][sel]` (inflates the whole member), `4fc865b` (the
streamed commit, whose reversed path kept a 24-byte run table), and this HEAD. The 1-minute load
average stayed between 5 and 7 on 8 threads.

| selection | `np.load` time (IQR) / peak | `4fc865b` time (IQR) / peak | HEAD time (IQR) / peak |
|---|---|---|---|
| `[:, :, :]`, forward | 118.6 ms (32.4) / 25.8 MiB | 65.0 ms (11.3) / 12.9 MiB | 62.1 ms (5.7) / 12.8 MiB |
| `[:, :, 10:20]`, forward | 104.0 ms (11.5) / 15.1 MiB | 71.6 ms (17.4) / 2.1 MiB | 62.1 ms (8.1) / 2.1 MiB |
| `[::-1, :, :]`, reversed outer | 108.4 ms (9.2) / 25.9 MiB | 63.8 ms (12.5) / 12.9 MiB | 64.3 ms (9.4) / 12.9 MiB |
| `[:, :, ::-1]`, reversed inner | 111.8 ms (30.4) / 25.8 MiB | 619.8 ms (169.5) / 156.9 MiB | 224.6 ms (96.1) / 12.9 MiB |

The 4fc865b row shows the run table: the reversed inner axis is 6.3 M one-element runs at 24 bytes
each, about 150 MB over a 12 MiB output. HEAD holds the output and nothing per run. The reversed inner
selection is still about 2x `np.load` in time, because each element is one decoder call; a row
reversal (read the stored row forward, reverse it in place) would close that gap and is not done.
Not measured: other CPUs, the cluster, cold disk reads.

## MetaImage and NRRD (`read_metaimage`, `read_nrrd`)

`core/metaimage*.rs` and `core/nrrd*.rs` read `.mha`, `.mhd` (raw or zraw data) and NRRD 1 to 5
(inline or detached, raw or gzip). Output is in file axis order (x first) in Fortran layout. The affine
is in LPS for MetaImage and for NRRD `left-posterior-superior`, and in RAS for NRRD
`right-anterior-superior`; `affine_frame` says which. Data is bit-exact against SimpleITK 2.5.8 and
pynrrd; the affine agrees within 1e-9 (`tests/test_metaimage.py`, `tests/test_nrrd.py`). Corrupt
input raises in a child process capped by `RLIMIT_AS` (`tests/test_volume_corrupt.py`).

Peak memory is the output plus a 32 KiB decoder window, a 64 KiB read buffer and at most 64 KiB of
header; a compressed slice skips its leading bytes through an 8 KiB scratch. There are no threads, so
the readers are fork-safe and the result cannot depend on a thread count.

Measured with `profile/volume_read.py` on an 11th Gen i5-1145G7 (AVX-512), 256x256x96 uint16 (12 MiB),
release build, one niced process. Peak RSS growth over the imported interpreter, 5 runs, from
`ru_maxrss`:

| file | native | SimpleITK |
|---|---|---|
| raw `.mha` | 12.7 MiB | 27.3 MiB |
| zlib `.mha` | 12.8 MiB | 27.3 MiB |
| zraw `.mhd` | 12.8 MiB | 27.4 MiB |
| raw `.nrrd` | 12.7 MiB | 27.3 MiB |
| gzip `.nrrd` | 12.8 MiB | 27.6 MiB |

Throughput is not claimed. Two runs on the same machine disagreed on the raw `.mha` path (6.1 ms against
28.4 ms in one, 17.6 ms against 4.8 ms in another), with IQRs of the same size as the medians, and the
load average moved between 8 and 28. The compressed paths are within the same noise of SimpleITK
(about 55 to 65 ms, zlib-backed on that side). The compressed bodies use flate2's default backend
(miniz_oxide); a zlib-rs or libdeflate backend was not tried. Not measured: other CPUs, the cluster, cold
disk reads.


## TWIX reader (`read_twix`, Siemens `.dat`, VB and VD/VE)

`profile/twix_read.py`: a 49.8 MiB synthetic VD file (16,000 imaging lines x 32 channels x 8 samples,
output 31.2 MiB complex64), one niced process per build on the i5-1145G7 (laptop, 2.60 GHz),
`RAYON_NUM_THREADS=1`, one warm-up, median of 9 calls, each call `read_twix(path)` (attrs and samples).
`syscr` is the read-syscall count of one call from `/proc/self/io`.

| build | median per call | read syscalls per call | child VmHWM |
|---|---|---|---|
| before: review branch (attrs and samples collected in one GIL release, attrs read 2 bytes per channel header) | 135 ms (173, 206 and 132 ms in earlier runs) | 544,008 | 67.3 MiB |
| after: one read per line, attrs from the samples' read | 24.4 ms (26.5, 30.5 and 38.8 ms in other runs) | 32,008 | 66.7 MiB |

The import-only floor is 14.1 to 14.5 MiB. Above it, the read peaks at 52 to 53 MiB for a 31.2 MiB output;
the module doc's `out + one line + index` formula does not yet account for the other ~20 MiB, which
is not investigated. The original author's figures (53 ms, 79 MiB on 50 MB VD) are not in the
repository, so they are not quoted here; the numbers above are the re-measurement.


## BART `.cfl` and MATLAB v5 readers (vs numpy, scipy)

`profile/cfl_mat_vs_python.py`, one niced process on an Intel i5-1145G7 laptop (8 MiB cache, shared
with other builds: load average 4.5 to 8.6 during the runs). Each case runs in a fresh child; peak RSS
is VmHWM minus the import-only floor (50 MiB). Medians of 9 and 15 timed reads after warm-up, two
separate invocations:
- BART pair, 256x256x32 complex64 (16 MiB), whole array: `np.fromfile` 2.7 to 5.7 ms (2.8 to 5.8
  GiB/s); `read_cfl` 3.2 to 7.0 ms (2.3 to 5.0 GiB/s); peak +32 MiB for both, which is the output.
  The zeroed allocation was the gap. With the uninitialised decode (2026-12-03, same laptop, load
  average 11 to 16, 60 interleaved reps in one process): `np.fromfile` into a zeroed buffer 3.8 ms,
  into an empty buffer 3.1 ms, `read_cfl` 2.9 ms (min 2.4 ms). The rest is the page-cache copy.
- MATLAB v5, zlib-compressed float32 256x256x64, one slice along the last axis (0.25 MiB output):
  `scipy.io.loadmat` 74 to 87 ms, peak +33 MiB (it inflates the whole variable); `read_mat` 4.6 to
  4.9 ms (51 to 54 MiB/s of output, 16 to 18x), peak +1.2 to 1.4 MiB.
- Not measured: the v7.3 path, other machines, and a warm cluster node.


## torch `.pt` reader vs `torch.load(weights_only=True)`

`core/pt_read.rs` reads one tensor of a zip `.pt` file; the numbers are for reading every tensor of a
121 MiB state dict (float32 x7, float16, int64), bitwise equal to `torch.load`. `profile/pt_read.py`,
release build (fat LTO), one niced process on the i5-1145G7 with the load average at 5 to 9 from
other jobs, each variant in a fresh child, peak = child `VmHWM` above an import-only child:

| reader | median s (3 runs) | MB/s | peak MiB |
|---|---|---|---|
| `torch.load(weights_only=True)` | 0.037 to 0.074 | 1640 to 3260 | 282 to 298 |
| native, keeps every tensor | 0.075 to 0.109 | 1110 to 1620 | 122 to 129 |
| native, one tensor at a time | 0.029 to 0.035 | 3480 to 4190 | 17 |

Throughput is measured warm (page cache) and is not a clean win on this laptop: the native reader
re-parses the zip and pickle on every tensor read (10 parses here), and its wall time moved with the
load. Memory is the stable result: keeping every tensor peaks at about 0.45x of `torch.load`, and
streaming peaks at one tensor.


## ISMRMRD read: header-table bound and attrs (`read_ismrmrd`)

`profile/ismrmrd_read.py` times the 77 MiB-out read and the h5py path; the two rows below come from
the same file (616 imaging acquisitions and 5 others, 32 coils, 512 samples kept, 80.3 MiB on disk) on the i5-1145G7 laptop, one
niced process at a time, load average 4.1-4.5 (1 min) during the runs. Per-read costs are timed inside
the call (`Instant` around `table_bytes` and `attrs`, in a scratch build that is not shipped): median of
40 reads, warm-up discarded. The chunk index has 156 entries (621 rows in chunks of 4).

- Bound check (`table_bytes`, index walk included): median 48.5 us (min 36.8, max 116.4), 0.05% of a read.
- Attrs, GIL released inside the same detached call: median 137 us (min 124, max 291), 0.13% of a read.
- Whole read in a child process, 27 timed reads: median 105.8 ms (min 79.8); the host was shared, so
  wall medians from runs with and without either check (143-156 ms) do not separate the two costs.
- Peak: child `VmHWM` 107.1 MiB against 28.0 MiB for an import-only child, so the read adds 79.1 MiB,
  which is the 77.0 MiB output plus 2 MiB.

## npy whole-array read and the zero-fill question (vs numpy)

Measured 2026-12-03 on an Intel i5-1145G7 laptop, one niced process per call, shared box (load
average 3.7 to 6.4). Median of 31 interleaved reps after one warm-up, rotating order; VmHWM is the
peak above the value after `import numpy` and `spectramr_io`.

- npy 16 MiB float32, whole array: `np.load` 20.1 ms (IQR 16.6 to 36.6), VmHWM +16.1 MiB; native
  base (`numpy.zeros`) 22.1 ms (19.3 to 32.2), +16.6 MiB; native final (`numpy.empty`) 22.1 ms
  (17.7 to 34.2), +16.6 MiB. The spread overlaps: no speed-up is claimed.
- npy 819 KB float32, whole array: `np.load` 0.79 ms (0.61 to 1.04), VmHWM +0.9 MiB; native base
  0.82 ms (0.56 to 1.06), +1.4 MiB; native final 0.73 ms (0.57 to 0.89), +1.3 MiB.
- Zero fill for readers without `read_into_uninit` (NIfTI, HDF5), `numpy.zeros` (base commit)
  against `numpy.empty` + fill(0): 32 interleaved reps per case, 2026-12-04, same laptop (THP
  `always`, defrag `madvise`). 16 MiB: within noise (HDF5 3.00 vs 3.02 ms, NIfTI 2.76 vs 2.65 ms).
  96 MiB: HDF5 43.4 vs 115.2 ms, NIfTI 41.6 vs 119.4 ms. Readers without an override therefore keep
  `numpy.zeros` (`WRITES_EVERY_BYTE = false`); with that, 96 MiB HDF5 44.6 vs 43.4 ms and NIfTI 45.7
  vs 43.0 ms against the base.
- The same run, npy whole array: 16 MiB base 3.18 ms, `numpy.empty` 2.46 ms; 96 MiB base 36.4 ms,
  `numpy.empty` 116.9 ms. numpy madvises its `empty` allocations for huge pages, and faulting them
  in compacts memory: a numpy-only copy into 96 MiB takes 34.9 ms (`zeros`) against 77.3 ms
  (`empty`), and 42.4 against 40.0 ms with `NUMPY_MADVISE_HUGEPAGE=0`. Not measured on the cluster
  nodes, whose THP settings are unknown.

## DICOM series (vs pydicom)

`profile/dicom_vs_pydicom.py`, one niced process on an Intel i5-1145G7 laptop (load average 7 to 9
from other builds during the runs). Fixture: 96 MR slices of 256x256 uint16 in the page cache. Each
case runs in a fresh child; peak RSS is VmHWM minus the import-only floor (45 MiB). Medians of 9 timed
reads after warm-up, two invocations:
- Whole series (12 MiB output): `pydicom.dcmread` per file, stacked, 58 to 64 ms (187 to 207 MiB/s),
  peak +36 MiB; `read_dicom` 4.1 to 9.5 ms (1.3 to 2.9 GiB/s), peak +27 MiB. 6x to 15x faster.
- One slice of the same series (0.12 MiB output), selector `(48,)`: `read_dicom` 1.3 to 1.8 ms with
  8 threads and 2.3 ms with one (2026-12-03 re-run, 9 reps, load average 10 to 12: 1.4 ms and 2.3 ms).
  Peak +2 MiB over the numpy import floor. The earlier pydicom "0.6 to 0.7 ms" was one file read
  with `dcmread`, not an ordered series read. The library facade reads every header to order the
  series (`stop_before_pixels` on all 96 files), which is 40 ms here, so the Rust series read is
  about 20x faster than the facade. Its cost is the header scan: all 96 headers are needed for the
  IPP order and the spacing, so a series read cannot skip files.
- One file (256x256 uint16, not in a series folder): `read_dicom` 0.17 ms against
  `pydicom.dcmread(...).pixel_array` 0.9 ms. A file path never indexes its folder. Not done: a
  single-parse path for one file (the picked file is opened twice, once for the header and once
  for PixelData, because dicom-object exposes no PixelData offset). Not measured.
- Not measured: compressed transfer syntaxes, enhanced multi-frame objects, cold cache, other CPUs.

## Header-only reads and container probes (`read_headers`, `data/readers/containers.py`)

What a file stores, with no array decoded, on the native backend; the python backend answers the
same calls through the libraries, and neither keeps a handle open after a call.

| facade call | Rust | oracle | parity |
|---|---|---|---|
| `read_headers(path)` for `.nii`, `.nii.gz`, a pair's `.hdr`: `ArrayHeader(shape, dtype, affine, zooms, scl_slope, scl_inter)` | `core/nifti_header.rs` (the reader's `parse_header`, `affine`, `spacing`, attrs builder) | `nib.load` + `img.affine`, `get_zooms()`, `get_data_dtype()`, `dataobj.slope/inter` | bitwise on a 1152-case grid (8 dtypes, 2-D/3-D/4-D, sform/qform/both/neither, scaled, both byte orders, `.nii`/`.nii.gz`) and on pairs (`test_headers_nifti.py`) |
| `read_headers(path)` for `.h5` | `core/hdf5_list.rs` | `visititems` + `ds.shape`/`ds.dtype` | names, order, shapes, dtypes equal (`test_hdf5_probe.py`) |
| `containers.list_members(path, group)`, `has_member`, `read_attrs(path, name)` | `core/hdf5_list.rs`, attrs through `hdf5_source::attr_dict` | `f[group].items()`, `key in f`, `dict(obj.attrs)` | equal, type included; h5py's iteration order (bytes of the name, creation order under `track_order`) |
| `containers.read_string(path, key)` (`ismrmrd_header`) | `hdf5_list::string_bytes` | `f[key][()]` | `bytes` (vlen) / `np.bytes_` (fixed) equal for UTF-8, non-UTF-8, embedded NUL, null-term, null-pad and space-pad types |
| `native_only.is_ismrmrd_container` | the listing above | the h5py walk it replaced | same decision on 8 synthetic files |
| `containers.list_members(x.npz)`, `has_member` | `core/npz_list.rs` (central directory of `npz.rs`, headers of `npy.rs`) | `NpzFile.files` + `np.load(...)[k].shape/dtype` | equal, stored and deflated |
| `headers.read_dicom_elements(path, names)`; `force=True` also takes a buffer | `core/dicom_elements.rs` (the reader's dicom-rs parse up to PixelData; `force` framing from `core/dicom_bytes.rs`) | `pydicom.dcmread(stop_before_pixels=True[, force=True])` with `float(DS)`, `int(IS)`, stripped `str` | equal on explicit/implicit VR LE and explicit BE |

Peak memory per call, none growing with an array: NIfTI 544 header bytes (`.nii.gz`: the
inflater's 256 KiB input buffer and window plus 540 bytes; extension records 8 bytes at a time);
HDF5 the object headers and link tables of the group walked, plus the one string read; npz the
central directory plus one npy header (at most 1 MiB; deflated members inflated only to the
header's end); DICOM the data set up to PixelData. Each module's `//!` doc lists its differences
from the library, each pinned by a test. Not served, by name: data reads of a NIfTI pair (the
header reads; the single-file reader refuses the `ni1` magic), dangling or external links and
committed datatypes in a listing, compound dtypes other than complex (listed as `None`),
non-scalar string datasets, DICOM files without the Part 10 preamble, sequences and binary VRs.
`.pt` payload dicts, `mmap`, GIFTI/CIFTI and an in-memory bytes source are not served.

## Seeds and random streams (`rng/`, not wired)

`derive_seed(root, name, scope_items)` is byte-identical to `spectramr.core.seeding._hash`
(blake2b-64, person `spectramr-seed`); `rng/seed_golden_tests.rs` checks all 1,056 rows of
`tests/goldens/seed_golden.tsv` (`gen_seed_golden.py`: big and negative ints, unicode, empty scope,
and `SeedPlan.stream` for every non-verbatim declared stream). Name and scope-arity validation stay
in Python. A `Stream` is Philox4x32-10 keyed by that seed; draw `i` of each kind is a pure function
of (key, kind, i), so fills are chunk- and thread-independent. The counter layout and the bit
constructions are in `rng/stream.rs`; bounded integers (Lemire), permutations (Fisher–Yates) and
weighted k-of-n without replacement (exponential race) in `rng/draw.rs`. Equivalence:
distribution-only against torch/NumPy. Float64 normals use the platform libm, so they are bitwise
per platform only; float32 normals (`rng/normal.rs`) are their own kind, Box–Muller in float32 with
Cephes polynomials and SIMD Philox batches, the same bits on every CPU. Bindings: `derive_seed`,
`stream_fill_uniform`, `stream_fill_normal` (scoped threads above 1 MiB).

`stream_fill_normal` into float32 (1, 256, 256, 64), i5-1145G7, median of 20 after 3 warm-ups,
two runs (ms): 1 thread 17.9 / 18.3 (was 84.2 with float64 Box–Muller rounded), `torch.randn`
12.4 / 12.4; 4 threads 5.1 / 5.1 (torch 12.3, single-threaded). Plane `Noise` on that volume:
20.7 / 21.0 at 1 thread, 6.3 / 6.4 at 4; `x + torch.randn_like(x) * std` 25.6 / 25.6.

## Centred FFT (`kernels/fft`, rustfft 6.4.1, not wired)

`fft2c`/`ifft2c`/`fft2c_into` follow `fft_ops.fft2c`; `fftc_into` and
`fftc_inplace` take any axes and `convention="centred"` (`fft2c`, `fftnc`, `fft1c`) or
`"torchio"` (upstream torchio `fftshift(fftn(x))`, inverse `ifftn(ifftshift(k))`). Inputs are
C-contiguous complex64 or complex128 arrays. The GIL is released and an overlapping `out` is refused.
The shifts are exact index rolls in the copies, and odd lengths are included. Peak memory:
`out + threads × (tile + rustfft scratch)`. The tile is about 128 KiB, and at least 4 columns of
the longest non-last axis. The rustfft scratch is 0 to n for the measured lengths (17, 31, 97, 256,
320) and 4.3 n for the prime 4099. Parallel over the leading-axis units with `scoped_par`; one
image runs inline. Results are bitwise equal at 1, 4 and 7 threads. Differences from the owner:
complex128 stays complex128, and real or real/imag-stacked input raises (`_to_complex` reinterprets
it). SIMD is rustfft's run-time dispatch; the copy loops are not `multiversion`.

Error is `max|a-b| / max|b|` against the goldens from the owner (`tests/goldens/gen_fft_golden.py`).
For complex64 the measured error is 3.2e-7 and the bound is 1.3e-6. For complex128, against torch's
float64 sequence (`fft2c` always returns complex64), it is 8.8e-16 with a bound of 4e-15. Torchio's
convention measures 1.6e-7 in complex64 and 3.2e-16 in complex128. At 2×4×256×320 the native
result is 1.7e-7 from a float64 truth, and torch's `fft2c` is 1.6e-7.

Throughput on an i5-1145G7 (`profile/_bench_fft.py`), complex64, full centred op. Each value is the
median of 20 calls after 3 warm-up calls, in Melem/s, from two runs. Torch ran with `set_num_threads` equal to the native thread count; NumPy is
single-threaded:

| shape | threads | native `fft2c_into` | torch `fft2c` | numpy shift-fft2-shift |
|---|---|---|---|---|
| 16×256×256 | 1 | 169 / 173 | 215 / 218 | 92 / 94 |
| 16×320×320 | 1 | 221 / 212 | 198 / 202 | 95 / 96 |
| 16×256×256 | 4 | 520 / 507 | 258 / 261 | 92 / 94 (1 thread) |
| 16×320×320 | 4 | 495 / 508 | 236 / 231 | 96 / 94 (1 thread) |

On one thread at 256², torch is about 25% faster: it uses a sign pattern on even sizes, and torch
reports MKL available and AVX512 dispatch. At 320² the two are level. On 4 threads native is about
2× faster than torch on 4 threads, and 2.4–2.5× faster than torch on 1 thread.

## Non-uniform FFT (`kernels/nufft`, `py/nufft.rs`, rows 30 and 31)

One 2-D gridding NUFFT for every non-Cartesian caller: rows 30 and 31, D59, and later the
ISMRMRD non-Cartesian reconstruction. `nufft2d_forward_into(traj, images, out)` computes
`y_j = sum_n x_n exp(-i k_j . (n - N/2))`. `nufft2d_adjoint_into(traj, samples, out, weights=)` is
its exact adjoint. `nufft2d_dcf[_into](traj, h, w, iterations)` is Pipe-Menon density
compensation. The trajectory is float32 `(2, M)` in radians per voxel, with row 0 on image axis 0.
Buffers are C-contiguous complex64 and batched over leading axes. The GIL is released, and an
aliased `out` is refused.

The parameters are the owners' `torchkbnufft` defaults: a `2N` grid, Kaiser-Bessel width 6,
`kbwidth` 2.34 and order 0, read from its signatures; the table phase its DCF keeps was inferred
from its behaviour.
The window is evaluated directly once per trajectory (`Plan`, f64 `I0` series), not interpolated
from a table. The uniform DFT is `kernels::fft` (`Conv::Plain`); the adjoint's inverse is the
forward DFT of the conjugate. float32/complex64 only: callers narrow float64 first, as the owners do.

Parallelism uses scoped threads (fork-safe). The forward gather is split into fixed runs of
samples. The adjoint scatter is split into fixed 16-row bands of the grid. Each band visits the
samples that reach it in the plan's fixed order and writes only its own rows, so every cell sums
in one order. Bytes are equal at 1 and 4 threads. The DCF is serial, because it runs once per
trajectory and is cached by callers. There is no SIMD variant of our own: the gather and scatter
address wrapped, data-dependent cells. Peak memory is `out + 8 K0 K1 (grid) + <= 8 K0 K1 (FFT
column copy) + M (12 + 8 J) (plan)` bytes, `M (8 + 8 J)` more while the plan is built (per-run taps
and their joined copy), plus `16 M J + 8 K0 K1` for the DCF.

Error is `max|a - b| / max|b|` (`s/err_nufft.py`, random trajectories in `[-pi, pi]`):

| case | owner vs exact DFT | native vs exact DFT | native vs owner |
|---|---|---|---|
| forward, 9x13 / 16x16 / 15x12 / 32x28 | 1.07e-3 / 1.19e-3 / 9.8e-4 / 1.13e-3 | 5.4e-6 / 1.1e-5 / 7.8e-6 / 9.4e-6 | 1.07e-3 / 1.19e-3 / 9.8e-4 / 1.13e-3 |
| adjoint, same sizes | 6.9e-4 / 9.6e-4 / 7.6e-4 / 9.1e-4 | 7.4e-6 / 2.8e-5 / 2.6e-5 / 3.0e-5 | 6.9e-4 / 9.6e-4 / 7.6e-4 / 9.1e-4 |

The owner's error is not its 1024x table: native and owner both approximate the exact sum, and
the owner sits about 100x further from it. The parity tolerance against the owner therefore
follows the owner's own error (`OWNER_TOL` 2e-3). Adjointness `|<Ax, y> - <x, A^H y>| / |<Ax, y>|`
is at most 2.4e-7 native and 3.6e-7 owner. The DCF is within 9.5e-4 of the owner's per sample.

Throughput at 256x256 with 50,176 samples (196 radial spokes), median of 10 calls on the laptop
(`s/bench_nufft.py`, `torch.set_num_threads` matched). A native call builds its plan (window taps)
on every call; `torchkbnufft`'s operator objects are built once outside the timing:

| threads, coils | forward native / `torchkbnufft` | adjoint native / `torchkbnufft` |
|---|---|---|
| 1, 1 | 42.0 / 148.0 ms (1.19 / 0.34 Msamples/s) | 42.5 / 179.4 ms |
| 1, 8 | 96.6 / 340.3 ms (4.16 / 1.18 Msamples/s) | 102.8 / 300.5 ms |
| 4, 1 | 18.6 / 40.7 ms (2.69 / 1.23 Msamples/s) | 19.2 / 93.5 ms |
| 4, 8 | 33.6 / 229.1 ms (11.9 / 1.75 Msamples/s) | 47.8 / 265.3 ms |

The plan alone is 39.9 ms on 1 thread and 18.8 ms on 4. Rows 30 and 31 cache it per image size.
Peak RSS (`s/rss_nufft.py`, child `ru_maxrss`, 4 threads, the 8-coil forward and DCF-weighted
adjoint) over a child that imported the same modules and built the same trajectory: native +4 MiB
(874 to 878), `torchkbnufft` +81 MiB (874 to 955).

### Toeplitz normal operator (`kernels/nufft/toeplitz.rs`, row 31)

`Toeplitz::new(geo, k0, k1, weights)` builds `A^H W A` once per trajectory: the weighted adjoint
of ones on a `2N` image (grid `4N`, the same window) laid out circularly on the `2N` grid and
transformed (`8 (2 N0)(2 N1)` bytes held). `apply_into` pads each item into the `2N` grid, runs a
forward DFT, multiplies, runs the inverse as the forward DFT of the conjugate and crops; the
padding prunes the row passes to the `N0` filled or kept rows. Errors of the output's peak
(Rust tests, 9x13 to 24x31): against the exact `A^H W A` <= 3.6e-6 (`EXACT_RTOL` 2e-5), against
`forward_into` plus the weighted `adjoint_into` <= 2.2e-5 (`DIRECT_RTOL` 1e-4; the owner's
`ToepNufft` against its own pair: 1.6e-5). Bytes equal at 1 and 4 threads. Items run one per
thread with inline DFTs; a lone item threads its DFT passes only from an 8 MiB grid, because a
lone 256x256 item measured 3.37 ms inline and 3.52 ms on 4 threads.

Bindings (`py/nufft_toeplitz.rs`): `nufft2d_toeplitz_kernel(traj, h, w, weights=None)` returns the
`(2H, 2W)` kernel DFT (`torchkbnufft.calc_toeplitz_kernel` divided by `4 H W`, the scale its
`ifftn` applies) and `nufft2d_toeplitz_apply_into(khat, images, out)` applies it to `(..., H, W)`
(`Toeplitz::from_khat` / `apply_khat_into`, no copy of the kernel). On tensors,
`spectramr_io.toeplitz_kernel` and `toeplitz_apply` are the `nufft:toeplitz_kernel` and
`nufft:toeplitz_apply` rows of `coverage.TENSOR_OPS`: the device picks the backend and an input
that requires grad raises. The CUDA path (`backend/cuda/nufft/toeplitz.rs`) builds the kernel with
the device adjoint and cuFFT (one wait, for the trajectory check) and applies it as pad, cuFFT,
multiply, inverse cuFFT, crop without a host sync; the MRF spiral stage's convolution is the same
code (`convolve_grids`). `tests/test_nufft_toeplitz_cuda.py` holds it to the host within `2e-5` of
the peak and to `ToepNufft` within `1e-4`; `profile/bench_nufft_toeplitz.py` times both.

## Selection, Gaussian and resampling kernels (`kernels/{select,conv,interp}`)

These are the numeric cores for the torchio-named operations; the operations themselves are not
built yet. Bindings: `kth_value`, `quantile_torch`, `percentile_numpy`, `min_max`, `topk_into`,
`argsort_into`, `gaussian_filter_into`, `correlate1d_into`, `gaussian_weights`, `resample_into`,
`warp_bspline_into`, `bspline_control_grid`, `affine_py_inverse`. Inputs are borrowed C-contiguous
arrays and outputs are caller-owned. An overlapping `out` is refused, and the GIL is released.
The Gaussian and resampling kernels take a thread count and are bitwise equal at 1, 3, 4, 7 and 8
threads (tested); the selection kernels are single-threaded. Goldens come from the owners
(`tests/goldens/gen_{select,conv,interp}_golden.py`); tests are `tests/test_{select,conv,interp}.py`.

**Selection.**
- `quantile_torch` is `core/quantile.py::robust_quantile`. It ranks in the data dtype, as torch 2.13
  does (`pos = q·(n−1)`), uses torch's fused CPU `lerp` (an `fma` from the nearer end), and decimates
  by stride above 2^24. torch 2.14 ranks in float64, so its goldens would need regenerating.
- `percentile_numpy` is `np.percentile(x, tuple(p))` as `RescaleIntensity` calls it. It returns float64,
  subtracts in the data dtype, and lerps from the nearer end. At `p = 100` it does the index −1 dance,
  so an infinite maximum gives NaN, as in NumPy.
- Both are **bitwise** on all 9 golden cases (ties, ±inf, NaN, float64, decimation).
- `kth_value`, `min_max`, `topk_into` and `argsort_into` (stable) are bitwise against torch and NumPy
  for float32, float64 and the integer dtypes.
- Selection is O(n) through `select_nth_unstable` on one scratch copy.
- Production (no `parity` feature): `topk_into`, `kth_value`, `kth_value_into` and `argsort_into`;
  `topk_into` and `argsort_into` take `rows=` (select along the last axis of a `(rows, n)` array) and
  `argsort_into` takes `descending=`. `quantile_torch`, `percentile_numpy` and `min_max` stay
  parity-only (no shipped caller).
- On tensors, `spectramr_io.topk`, `kthvalue` and `argsort` (`selection.py`) are the `select:topk`,
  `select:kthvalue` and `select:argsort` rows of `coverage.TENSOR_OPS`: CPU runs the native kernel,
  CUDA runs torch's segmented sort on the caller's stream, neither synchronises the host.

**Tie rule** (`stable=True`, the default, on both devices): among equal values the lower index comes
first, for largest and smallest top-k and for ascending and descending argsort; NaN equals NaN and is
above `+inf`; `-0.0 == 0.0` (the CUDA entry folds `-0.0` onto `0.0` in the sort keys only and gathers
the values from the input). Where torch differs (torch 2.14, CPU; CUDA in `profile/select_ties.py`):

| | torch | `spectramr_io.selection` |
|---|---|---|
| `topk` values | sorted | identical (NaN largest in both) |
| `topk` indices among equal values | unspecified (`[1,3,3,3,0,3]`, k=3 → `[3,5,2]`) | lower index first (`[1,2,3]`) |
| `argsort` (`stable=False`) among equal values | unspecified | lower index first on CPU; torch's order on CUDA |
| `argsort(stable=True)` | lower index first | identical |
| `kthvalue` value | the k-th order statistic | identical up to the sign of a zero |
| `kthvalue` index | one of the tied positions | not returned |
| float16 / bfloat16 | native | CPU widens to float32 (exact) and narrows back; CUDA native |

`stable=False` on CUDA calls `torch.topk` / `torch.argsort` directly: same values, torch's tie order.

**Gaussian.** `gaussian_filter_into` and `correlate1d_into` follow `scipy.ndimage` exactly as
`data/volumes/noise.py::blur` calls it: reflect mode, `truncate=4`, an axis with σ ≤ 1e-15
skipped, passes along axes 0, 1, 2 with float32 intermediates, and float64 line sums in
`NI_Correlate1D`'s symmetric order. The other boundary modes (`mirror`, `nearest`, `wrap`,
`constant`) replay `NI_ExtendLine`'s loops, so a radius longer than the line matches scipy too.
- With scipy's weights injected the result is **bitwise** on all 6 golden cases.
- With this kernel's own weights (libm `exp`) the results were float32 bitwise on 5 of 5 cases and
  float64 at 2.6e-16 relative (53 of 720 voxels differ by one ulp). The tests bound float32 at 1 ulp
  and float64 at 1e-14 relative.
- Bitwise output cannot be guaranteed with computed weights. NumPy's AVX-512 `exp` differs from libm
  by an ulp on 868 of 17,600 taps tried; the operation layer can pass NumPy's weights when bitwise
  output is required.

**Resampling.**
- `resample_into` follows SimpleITK's `ResampleImageFilter` with an optional chain of affines.
- `warp_bspline_into` with `bspline_control_grid` is `ElasticDeformation`: `BSplineTransformInitializer`,
  then an order-3 `BSplineTransform`.
- Reachable from production: `nearest`, `linear` and `bspline`. `cubic` maps to `bspline`.
  `gaussian`, `label_gaussian`, `hamming`, `cosine`, `welch`, `lanczos` and `blackman` raise
  "not implemented"; any other name raises.
- Ported ITK 5.4 conventions:
  - the linear-transform scanline rule: voxel i samples at `start + (i/N)(end − start)`;
  - the SSE2 `Floor` and `RoundHalfIntegerUp`;
  - the `[-0.5, n-0.5)` inside test;
  - linear interpolation's skipped lerps;
  - the float32 clamp to ±FLT_MAX on output;
  - the B-spline decomposition (horizon 18, `pow` loop on short lines);
  - mirror boundaries;
  - the initializer's 1/8-voxel margin and float32 corner points;
  - the transform's valid region with its 6-ulp nudge.
- Measured against SimpleITK 2.5.6 on 24 golden cases. Every axis-aligned case is **bitwise**:
  resample, `Affine` (scale, Euler, translation, `default_pad_value="minimum"`) and elastic; nearest,
  linear and B-spline; float32, float64 and int16 labels; depth-1 slices; 2 channels. The elastic
  control grid equals `GetFixedParameters()` exactly.
- The oblique (20°) golden grid is bitwise for nearest, linear and B-spline (was 10 of 1430 nearest
  voxels on half-integer ties and 9.4e-8 linear before the SVD port).
- `affine_py_inverse` matches `TransformPoint` to 3e-14.
- Label maps use nearest and are bitwise on oblique grids too: `kernels/interp/svd.rs` ports
  `itk::Matrix::GetInverse` (vnl's SVD over netlib `dsvdc`), so half-voxel ties round as ITK's
  do. The output origin of a spacing target on an oblique grid can still differ from the owner's
  by an ulp (numpy's `gemv`), which moves a linear sample by an ulp. Integer input with linear or
  B-spline raises.
- The torch axis-aligned path from `5761b826eb` (`resample_torch.py`) is 4.8e-7 from SimpleITK on
  the benchmark volume.

**Peak memory.**
- `quantile_torch`: `min(n, 2^24)` elements of scratch. `quantile_torch_threads` (the
  normalization scale): no copy of x up to `2^24` elements; a `~n^(2/3)` sample and the elements
  bracketing the two ranks (`kernels/select/bracket.rs`), plus 1024 elements per thread.
- `kth_value`: one copy of x. `percentile_numpy`: a 16-bit key histogram and a copy of the
  buckets that hold its ranks (radix select, `kernels/select/order.rs::stats_of`).
- `topk_into`: `8n` bytes.
- `argsort_into`: `out` plus the stable sort's ≤ `4n`-byte buffer.
- Gaussian: `out + threads·16·(n_axis + 2r)·8` bytes.
- Anti-aliased resample: `out`, one float32 and one float64 copy of a channel, and the line tiles.
- Resample: `out + Ny·Nz·48` bytes of scanlines, plus `N_in·8` bytes of float64 coefficients for
  B-spline (one channel at a time) and `threads·16·n_axis·8` bytes while prefiltering.

**Throughput** on an i5-1145G7 (AVX-512, 8 threads), measured with a scratch script that is not
committed. Each value is the median of 20 calls after 3 warm-up calls, in ms, from two runs.
SimpleITK and torch ran with the native thread count; scipy and NumPy are single-threaded. "1.5×
grid" is read as spacing ÷ 1.5 (1×1×2 mm → 192×192×96), an upsample, so the owner `Resample`
never reaches its anti-aliasing path here; torchio's `Resample(1.5)` (a 1.5 mm target) is a
different operation.

| operation | threads | native | existing path |
|---|---|---|---|
| linear resample 1×128×128×64 → 192×192×96 | 1 | 65.5 / 65.5 (was 81.2 on this machine) | sitk filter 62.0 / 62.5; owner `Resample` 80.1 / 88.6; torch 130.2 / 136.2 |
| same | 4 | 18.9 / 19.1 (was 23.2) | sitk filter 17.6 / 17.4; owner `Resample` 39.3 / 39.3; torch 73.2 / 68.9 |
| Gaussian σ = 1.5, 128×128×64 float32 | 1 | 6.0 / 6.0 | scipy 15.7 / 15.7 |
| same | 4 | 1.7 / 1.8 | scipy 15.8 / 15.7 |
| `Blur((1, 1, 1))` 1×256×256×64, spacing 0.9×0.9×2 | 1 | 21.5 / 21.7 (was 72.0) | owner 62.6 / 62.8 |
| same | 4 | 9.1 / 9.0 (was 21.2) | owner 59.6 / 59.9 |
| `robust_quantile(q=0.995)`, 8×256×256 float32 (native is single-threaded) | 1 | 1.13 / 1.15 | 9.72 / 9.50 (`host_select` 3.81 / 3.77) |
| same | 4 | 1.24 / 1.16 | 3.92 / 3.46 (`host_select` 1.03 / 0.98) |
| `np.percentile((0.5, 99.5))`, same input | 1 | 3.02 / 3.09 | 7.65 / 8.10 |
| `RescaleIntensity(percentiles=(0.5, 99.5))` 1×256×256×64 float32 (N(500, 100)) | 1 | 25.6 / 25.6 (was 46.6) | owner 35.2 / 35.0 |
| same | 4 | 19.6 / 19.6 (was 46.5) | owner 32.2 / 33.3 |
| `Resample(2, antialias=True)` 1×256×256×64 float32 (ITK recursive Gaussian, then linear) | 1 | 99.9 / 101.4 | owner `Resample` 281.4 / 287.3 |
| same | 4 | 36.2 / 36.1 | owner `Resample` 123.2 / 125.0 |

Where the existing path is faster:
- The SimpleITK filter beats the native resample by about 1.45× on one thread and 1.1–1.5× on four.
  The per-voxel interpolation is generic over the three cases and has not been specialised.
- scipy beats the native Gaussian by about 1.4× on one thread. The native kernel gathers lines into
  a float64 tile, which scipy does not; it pulls ahead only from 2 threads.
- On four threads, `robust_quantile(host_select=True)` is level with the native quantile.

**Not done.**
- The `default_pad_value` modes `mean` and `otsu`, which belong to the operation layer.
- The windowed-sinc and Gaussian interpolators.
- The torch elastic path (`elastic_torch.py` imports a module that no longer exists).

## Goldens from the retired Python readers (DICOM, MAT, PNG)

The Python data path is being deleted, so where a Rust reader differed from it, the Rust reader now
returns the old result. The oracle is a frozen golden, not a live Python reader:
`tests/goldens/{dicom,mat,png}_strategy.npz` hold each case's input file bytes and the Python output,
with the library versions; `tests/goldens/make_*_golden.py` regenerate them while the Python path
still exists (`PYTHONPATH=src python native/tests/goldens/make_dicom_golden.py`).

- **DICOM** (`read_dicom(..., float_dtype="float32" | "float64")`): bitwise `DicomStrategy` in
  single and double precision. A lone RescaleSlope or RescaleIntercept is applied with the other at
  its identity; float32 rescales as NumPy does (`f32(x) * f32(slope)`, then `+ f32(inter)`, each
  rounded), so the route casts nothing. Slice order, affine and Enhanced MR frames still differ
  (`core/dicom_plan.rs`); that is an open owner decision.
- **MAT v7.3**: the HDF5 dataspace's axes in C order, as h5py and `MatStrategy` returned them
  (MATLAB's dims stay in `attrs["matlab_dims"]`), read as the HDF5 box with no transpose. Bitwise for
  real, complex, integer and logical data, 1-D to 4-D, except where `MatStrategy` built complex values
  as `real + 1j * imag`: an infinite or NaN imaginary part gave a NaN real part, and -0.0 became +0.0.
  `tests/test_mat_golden.py` pins exactly those cases.
- **PNG** (`read_png(path, mode="L")`, `core/png_luma.rs`): bitwise Pillow 13 `convert("L")` for every
  kind (grey 1-16 bit, grey+alpha, RGB, RGBA, palette, tRNS, Adam7). The as-stored `read_png` is
  unchanged.

## Patch samplers, grid aggregator, Queue and loader (`sampling/`, `py/classes/{patches,loader}.rs`, not wired)

`spectramr.data.plane` exports torchio's `UniformSampler`, `WeightedSampler`, `LabelSampler`,
`GridSampler`, `GridAggregator`, `Queue`, `SubjectsDataset` and `SubjectsLoader`. The loader's
`num_workers` are threads of `core/scoped_par::Ordered` (one pass, index-ordered, at most
`workers x prefetch_factor` batches ahead); each job takes the GIL for the Python dataset item and
collate, and the kernels they call release it. The Queue's workers also draw each visit's patches,
so the consumer only fills, shuffles and pops. Every sample runs in `draw_scope(index,
pass_index=pass)`, so a pass is bitwise the same at 1 and 4 threads (tested). A loader or queue
given a role (its `draw_role`, `train` or `val`, set by the director) roots its scopes at
`derive_seed(root, "data_sample", ["plane|role|<role>"])`, so the roles draw differently; the Rust
stages read that root from the scope and carry no key of their own. Per-sample degradation streams
(run seed, transform, file id, slice) are not rooted at the scope and do not change. Bitwise against
`data/volumes`: admissible centres, label probabilities, grid locations, patches given their
location, every aggregator voxel. Distribution-only: which corner or centre is drawn, the subject
and patch shuffles.

Queue pass (8 subjects 1x128x128x64 float32 in memory, patch 64^3, 8 patches per volume,
`max_length=32`, batch 4, no transform), one niced process per configuration on the i5-1145G7,
median of 5 passes after one warm-up, two runs each. Time is from runs that sampled RSS (cheap);
memory is the peak PSS of the process plus its workers above the post-import, post-data level,
from runs that sampled `smaps_rollup` (which slows every pass by about 20%). PSS splits the
copy-on-write pages a forked worker shares with its parent; summed RSS would count the parent's
600 MiB once per worker.

| implementation | workers | ms per pass | patches/s | peak PSS above base |
|---|---|---|---|---|
| plane (threads) | 1 | 33 / 32 | 1919 / 2025 | 89 / 89 MiB |
| plane (threads) | 4 | 32 / 39 | 1973 / 1640 | 85 / 93 MiB |
| `data/volumes` (processes) | 1 | 85 / 82 | 755 / 777 | 104 / 103 MiB |
| `data/volumes` (processes) | 4 | 115 / 116 | 556 / 553 | 147 / 129 MiB |
| torchio 1.2.1 (processes) | 1 | 87 / 86 | 739 / 748 | 97 / 100 MiB |
| torchio 1.2.1 (processes) | 4 | 108 / 114 | 592 / 562 | 129 / 130 MiB |

Four threads are no faster than one here because in this measurement the workers only copied
subjects: every patch was cropped on the consumer thread. Since the workers draw the patches the
plane takes 42-46 ms at 1 thread and 34-36 ms at 4 (PSS-sampled runs, peak 91-112 and 125-129 MiB).

With the native chain `Compose([RandomFlip(axes=(0, 1, 2)), ZNormalization(), RandomNoise(std=0.1)])`
on the same 8 subjects (ms per pass, median of 5, two runs; `loader` is
`SubjectsLoader(dataset, batch_size=2)` alone, `queue` the Queue pass above end to end):

| implementation | mode | 1 worker | 4 workers |
|---|---|---|---|
| plane (threads) | loader | 204 / 205 | 70 / 72 |
| plane (threads) | queue | 237 / 239 | 89 / 89 |
| `data/volumes` (processes) | loader | 132 / 131 | 125 / 111 |
| `data/volumes` (processes) | queue | 129 / 129 | 161 / 145 |
| torchio 1.2.1 (processes) | loader | 325 / 327 | 177 / 173 |
| torchio 1.2.1 (processes) | queue | 357 / 348 | 204 / 212 |

The plane scales 2.9x on four threads. Its one-thread time is kernel time: with kernels on one
thread, as inside a pool worker, `RandomNoise` takes 22.0 ms per subject (torch's `randn`
8.8 ms), flip 0.6 and z-normalisation 1.0, which is 191 of the 205 ms; the GIL-held Python is the
remaining ~7%. Not measured: file-backed subjects, the cluster.

Stage chain (`transforms/stage`, `py/classes/{chain,item_pass,collate}.rs`): `Flip`, `RandomFlip`,
`ZNormalization`, `Noise` and `RandomNoise` are Rust stages that draw, gate and record history
themselves; a `Compose`/`OneOf` tree is one chain run without the GIL, and a Python step takes it
for that step only. A stock `SubjectsDataset` with the default collate runs each batch as lift,
chain and a Rust collate. Peak memory per worker is the stage outputs of one batch plus the
stacked batch. Same chain and subjects as above, base = the merged `feat/native-plane` wheel
(Noise already on the f32 stream), ms per pass, median of 5, two runs, `lam` adds a `Lambda`
after the flip:

| path | mode | 1 worker | 4 workers |
|---|---|---|---|
| base | loader | 70.6 / 73.9 | 35.3 / 39.9 |
| stage chain | loader | 65.0 / 63.1 | 28.7 / 37.3 |
| base | loader, lam | 74.4 / 76.2 | 37.8 / 38.6 |
| stage chain | loader, lam | 76.2 / 77.0 | 43.1 / 41.2 |
| base | queue | 94.8 / 94.6 | 61.7 / 54.8 |
| stage chain (queue not ported) | queue | 101.6 | 54.6 |

The `lam` loader at 4 workers is about 10% slower: each Python step hands the subject back,
runs it and lifts it again.

Every stock operation, `RandomGamma` included (its log-gamma draws go through libm `exp`), is a
Rust stage. A queue visit with a stock `UniformSampler`, `WeightedSampler` or `LabelSampler` runs
on the item path; the weighted ones read their map with the GIL held once per visit and draw
centres from `sampling::weighted`'s table (the frozen `queue+` digests are unchanged).

## Project transforms (`transforms/project`, `spectramr.data.plane.project`, not wired)

The project's `data/transforms/` classes, built beside their owners under the same names (the
checkpoint signature hashes class names); nothing is registered or used by a chain builder yet.
A Rust stage is a composition of existing kernels; a Python step runs the owner's
`apply_transform`. Tensor entries that are not images (`coil_keep`, `noise_covariance`,
`acquired_extent`) and `str`/`bool`/`int`/`float` entries (stamps such as
`coil_compression`) are lifted and handed back when a stage writes them; an image a stage builds
shares its source's tensor and is materialised by a copying call like any copy-on-write image.
Parity tests run each owner on its backend's subjects (torchio and `data/volumes`) and compare
keys in order, image classes, data bytes, affines, tensor entries and history
(`tests/unit/data/plane/project/`); the `project[...]` digests freeze the plane's outputs.

All 61 rows of the inventory (`~/.cache/plane_design/inventory.md`, section 3): the 59
`Transform` subclasses under `data/transforms/`, `TracedCompose` and `NormalizeTransform`.
`SimulateULFFromHF` (inventory row) was deleted with the ULF/VLF simulators; files are under
`src/spectramr/data/transforms/`. Status: Rust stage, Python step by design (reason), planned,
or not portable (reason). No row is not portable: each needs only kernels the native library has or can
compose, and the two NUFFT rows need one new gridding kernel.

| family | Rust stage | Python step | planned | not portable |
|---|---|---|---|---|
| 1 bookkeeping, guards, metadata | 7 | 3 | 0 | 0 |
| 2 coils | 6 | 0 | 0 | 0 |
| 3 normalization | 5 | 0 | 0 | 0 |
| 4 masks, undersampling, conversion | 10 | 0 | 0 | 0 |
| 5 layout and shape | 7 | 0 | 1 | 0 |
| 6 augmentations and physics | 21 | 0 | 1 | 0 |

| # | transform | file | family | status | composes / reason | parity |
|---|---|---|---|---|---|---|
| 1 | `StampAcquiredExtent` | `acquired_extent.py:20` | 1 | Rust stage | `project::bookkeeping` | bitwise |
| 2 | `RefuseSpatialAugmentationOfPaddedSlice` | `acquired_extent.py:44` | 1 | Rust stage | `project::bookkeeping` | bitwise; same error text |
| 3 | `_NoOpTransform` | `chain_bookkeeping.py:15` | 1 | Rust stage | `project::bookkeeping` | bitwise |
| 4 | `_SyncSubjectAttributes` | `chain_bookkeeping.py:27` | 1 | Rust stage | `project::bookkeeping` (a sync) | bitwise |
| 5 | `_ValDebugStats` | `chain_bookkeeping.py:82` | 1 | Python step | writes to the Python logger only | the owner's code |
| 6 | `_KSpaceToInputTransform` | `chain_bookkeeping.py:122` | 1 | Rust stage | `project::bookkeeping` (aliases) | bitwise (owner's debug line not logged) |
| 7 | `LoadAcquisitionMetadata` | `acquisition_metadata.py:108` | 1 | Python step | sidecar json/yaml/h5 reads into the Python schema | the owner's code |
| 8 | `LoadDWIMetadata` | `dwi_metadata.py:154` | 1 | Python step | `.bval`/`.bvec` sidecar reads | the owner's code |
| 9 | `EnsureSpatialConsistency` | `geometric.py:10` | 1 | Rust stage | `project::bookkeeping` (aliases) | bitwise |
| 10 | `TracedCompose` | `traced_compose.py:63` | 1 | Rust stage | a container: its members as one native chain (the plane `Compose`); on a snapshot step the owner's member loop and on the precision boundary the owner's `chain_precision` casts, both in Python; in a chain a Python step whose members run as one native chain | the members' level (tested with `CoilSubset`, whose unit-RSS maps are 2e-6 from the owner's, bitwise elsewhere), records included; record names, changed-key lists, casts, `half` pairs and refusal, and nesting as the owner's, both backends |
| 11 | `CoilDropout` | `coil_subset.py:150` | 2 | Rust stage | `coils::{dropout, apply, combine}`, `magnitude_threads` | bitwise given the owner's keep set; draws by distribution |
| 12 | `CoilSubset` | `coil_subset.py:198` | 2 | Rust stage | same | bitwise; unit-RSS maps 2 float32 ulp |
| 13 | `CoilWhitening` | `coil_whitening.py:115` | 2 | Rust stage | `kernels::linalg::{zca, mix}`, `coils::combine` (unit-RSS maps) | outputs at the rounding of a C-term sum (owner: MKL `cgemm`); identity covariance, unwhitener and record bitwise |
| 14 | `SVDCoilCompressionOnInput` | `svd_coil_compression.py:121` | 2 | Rust stage | `coils::compress`, `kernels::math::permute` | equal up to one phase (svd) or sign (eigh) per virtual coil and slice; projector at float32 rounding; stamp bitwise |
| 15 | `CoilCombineTransform` | `kspace_coil_transforms.py:115` | 2 | Rust stage | `coils::kspace` (shared with the dataset coil modes), `coils::combine::sense`, `kernels::math::reduce::rss`; the FFT is `kernels::fft::fft2c` | float32 rounding (FFT, sums); even real channels read as Re/Im pairs named `_real_input`; `rss` on an even slice count pairs adjacent slices as the owner's `fft2c` (S = 2, 3, 4 tested), named `_rss_volume_pairing` |
| 16 | `ESPIRiTSensitivityTransform` | `espirit_sensitivity.py:84` | 2 | Rust stage | `coils::espirit::espirit_threads` per slice, `kernels::math::elementwise::magnitude_threads`; per-instance byte-budgeted map cache (`EspiritCacheCore`) | maps 1e-4 against the owner on complex128 sources; on complex64 sources 5e-3 against the owner's complex64 run, which is itself 3e-3 off its complex128 one, while the plane's complex64 maps are 4e-8 from it (estimate accumulates in f64); stamps bitwise; owner's ACS refusals and messages; published-map mismatch raised as `ValueError` (owner: its subclass `CoilMapMismatchError`) |
| 17 | `ImageNormalizationTransform` | `normalization.py:1678` | 3 | Rust stage | `kernels::norm::{zscore, minmax, quantile_scale, divide, stats}` | min-max and percentile of `\|x\|` bitwise; paired layouts 1e-6 (torch's CPU float32 `sqrt` is not correctly rounded); z-score 8 eps; float64 and complex128 too (complex128 1e-12: torch's `abs` is not IEEE `hypot`) |
| 18 | `KSpaceNormalizationTransform` | `normalization.py:1192` | 3 | Rust stage | `kernels::norm::{scale::image_scale, stats::crop2, quantile_scale, divide, map::log_rescale}`, `masks::rules::{acs_lines, acs_window}` | `kspace` scale of complex k-space bitwise; interleaved and log 1e-5 (torch's float32 `sqrt`); image domains 1e-5 (FFT); stamps as the owner's; owner's magnitude-shape centre patch named `_patch_dims` |
| 19 | `NoiseGateTransform` | `ulf_noise_gate.py:78` | 3 | Rust stage | `kernels::select::order::kth`, `sample::cast` | bitwise (float32, float64, integers lifted to float32; NaN, ties, signed zeros) |
| 20 | `NormalizeTransform` | `transforms.py:11` | 3 | Rust stage | `kernels::norm::map` through `map_into` (an `nn.Module` on a tensor, no caller) | bitwise float32/float64, integers lifted to float32, strided input; float16, bfloat16, complex, CUDA and autograd tensors refused by name |
| 21 | `ForegroundMaskExtractor` | `foreground_mask_extractor.py:69` | 3 | Rust stage | `kernels::select::quantile_torch`, `magnitude_threads`; sidecar lookup stays in the shell (file read) | real inputs bitwise; complex `\|z\|` 1 float32 ulp; owner's refusals and messages |
| 22 | `PhysicsInformedMasking` | `tio_physics.py:78` | 4 | Rust stage | `masks::loader::plane` over `masks::line_sets::LinePlan::loader` and `masks::sle::{loader_mask, sle_budget}`; per-instance mask cache (`LoaderMaskCore`, picklable) | every output bitwise given the owner's mask (3 patterns, both line axes, float32/float64, real/complex/absent target); native band, budget and realised acceleration equal; outer draws Philox (seed `line_mask + n_lines`) by distribution |
| 23 | `AcquiredMeasurement` | `acquired_measurement.py:51` | 4 | Rust stage | line support per slice in the data's precision | bitwise (interleaved/complex, float32/float64, both axes, NaN lines); both guards and messages |
| 24 | `ComplementaryRepMasking` | `complementary_rep_masking.py:186` | 4 | Rust stage | `masks::rep::{pair_1d, grid_2d, m2_2d}`, `masks::traj`, `masks::poisson` (`masks::rep_draw`) | bitwise given the owner's draws, every mode, pattern and dtype (NaN, inf, signed zeros); owner's budget and refusal messages; native draws Philox keyed `(seed, file_id, slice, m1/m2)`, fixed across passes, by property; `poisson_disk` python backend by distribution |
| 25 | `RetrospectiveImageUndersampling` | `image_undersampling.py:32` | 4 | Rust stage | `kernels::fft`, `masks::generator` over every `MaskType` (`masks::{line_sets, line_draw, traj, sle}`) | 2e-6 given the owner's mask, every `MaskType` (float64 1e-12); equispaced, peripheral, radial and spiral equal natively; random types Philox (seed 42) by distribution |
| 26 | `KSpaceTruncation` | `kspace_truncation.py:65` | 4 | Rust stage | `stage::crop_pad::cropped`, `kernels::fft::fft2c` | k-space window bitwise; image domain 2e-6 (float64 1e-12); affines, `native_matrix`, `voxel_spacing_mm` bitwise; integer/float16 images and >1-d spacing refused |
| 27 | `PhysicsSynchronization` | `physics_sync.py:19` | 4 | Rust stage | `kernels::fft::fft2c` | 2e-6 (float64 1e-12) for complex, float and integer sources |
| 28 | `KeptMeasurementCheck` | `kept_measurement.py:163` | 4 | Rust stage | a guard | every refusal's type and message equal; a valid subject unchanged |
| 29 | `ScoutAcquisitionTransform` | `scout_acquisition.py:44` | 4 | Rust stage | byte window copy, `kernels::fft::fft2c` | k-space scout bitwise in any dtype; image scout 2e-6 (float64 1e-12) |
| 30 | `NonCartesianSimulationTransform` | `non_cartesian.py:41` | 4 | Rust stage | trajectories and their analytic DCFs by `masks::traj::{radial, spiral, epi, radial_dcf, spiral_dcf}` (EPI and the DCFs new), forward and DCF-weighted adjoint by `kernels::nufft`; trajectory, DCF and plan cached per image size on the shell's `NonCartesianCore` (`project::non_cartesian`) | images within `2e-3` and samples within `5e-3` of their peak (`IMAGE_RTOL`, `KSPACE_RTOL`), set from the owner's own error against the exact non-uniform DFT (worst measured 7.5e-4 on the image, 2.6e-3 on EPI samples on the grid edge; native 4e-5); trajectory and DCF within 2e-6 of their peak (libm vs SLEEF, float64 DCF sum); every pattern; float64, complex and integer inputs as the owner's `.float()`; target, keys and history as the owner's; noise given the owner's draws as the owner's, native noise from the sample's stream by distribution, refused outside a draw scope; unknown pattern raises the owner's error at construction (owner: at apply); an acceleration leaving no samples, and any extra keyword (the owner forwards it to the trajectory generator, which raises TypeError), refused by name |
| 31 | `MRFSpiralTrajectorySimulation` | `spiral_trajectory_sim.py:101` | 4 | Rust stage | parent arm by `masks::traj::spiral`, rotated by the owner's window angles (its `rotation_angles`, in the shell), Pipe DCF (`kernels::nufft::dcf`, the owner's table phase reproduced) and `A^H D A` as a Toeplitz convolution, as the owner's (`kernels::nufft::Toeplitz`: kernel from the DCF-weighted adjoint on a `2N` image, one pruned zero-padded DFT pair per item; items one per thread), the owner's flat-image scale through it; kernel and scale cached per image size on `MRFSpiralCore` (`project::mrf_spiral`) | within `2e-3` of the peak (`MRF_RTOL`), worst measured 4.2e-4 over 3 schedules, 1 and 6 frames, 32x32 to 256x256 (the owner's Toeplitz against its own direct pair: 1.6e-5; the native Toeplitz against the exact `A^H W A` <= 3.6e-6, against the native direct pair <= 2.2e-5); DCF within 9.5e-4 per sample of `calc_density_compensation_function`; every schedule; float64 and complex inputs; target, history and knob errors as the owner's; needs no `torchkbnufft`; `applied_record` lists no `num_turns_by_size` (the sizes are seen in Rust); plan options listed: `schedule`, `n_timepoints`, `seed` (run blocks), `frames_per_input`, `n_interleaves`, `dcf_iterations`; the arms' window (12 of 48) checked at 64 and 128 |
| 32 | `ComplexToRealTransform` | `kspace_coil_transforms.py:42` | 5 | Rust stage | `sample::layout::complex_to_channel_stacked`, block copy | bitwise interleaved and block, complex64/complex128 (owner narrows complex128 to float32); `complex_layout` written back |
| 33 | `SlabToChannel` | `slab_transforms.py:10` | 5 | Rust stage | byte permute (`kernels::math::permute`) | bitwise every dtype and shape |
| 34 | `SelectMiddleSlice` | `slab_transforms.py:71` | 5 | Rust stage | `stage::crop_pad::cropped` | bitwise every dtype and shape |
| 35 | `BundleMultiEcho` | `multi_echo.py:54` | 5 | Rust stage | siblings read in the shell by the native NIfTI reader (`readers.native.read_nifti`); cast (`sample::cast::cast_real`), permute from Fortran order and stack in `project::multi_echo` | bitwise (3-D/4-D, integer, float64, scaled, gzip, float64 compute); `torch.cat` and TE-mismatch errors as the owner's; a scaled echo under a float64 compute refused by name (reader scales in float32); 4-D echoes concatenated on their first spatial axis and an identity affine, as the owner (`multi_echo.py:101-104`); in a chain a Python step (the reads), the stack a Rust stage |
| 36 | `_EnsureMinimumSpatialSize` | `minimum_spatial_size.py:11` | 5 | Rust stage | `stage::crop_pad::padded` | bitwise; `acquired_extent` stamp shifted as the owner's |
| 37 | `_ResampleToReferenceTransform` | `resample_to_reference.py:10` | 5 | Rust stage | walk and branch (the owner's `_affine_origins_close`) in the shell; affine-aware branch = the plane `Resample` (its history entry first, as the owner's `tio.Resample` call); relabel and centre crop/pad in `project::resample_ref` (`stage::crop_pad`) | bitwise both backends; LabelMap rebuilt as ScalarImage and moved last, as the owner (`resample_to_reference.py:84-89`, `:146-151`); in a chain a Python step (the walk), the rebuilds a Rust stage |
| 38 | `SmartGeometricStandardization` | `geometric.py:53` | 5 | planned | follows PR #4753 (owner fix, not yet on this stack): `project::smart_geometric` reproduces the pre-fix owner and is not re-pinned until the fix lands; `kernels::interp::bilinear` (torch's two bilinear kernels and its nearest rule, coordinates shared with `bicubic`) per `(c, d, part)` plane; `stage::crop_pad` for non-square images (`project::smart_geometric`) | bitwise on torch's AVX2/AVX-512 kernels (float32, float64, complex64/128; nearest also uint8; `Ho + Wo` either side of torch's 128 switch); crop/pad bitwise every dtype; affine kept after a resize, as the owner (`geometric.py:191-192`, the spacing is then wrong); other dtypes refused by name |
| 39 | `CoordinateGridTransform` | `coordinate_grid.py:49` | 5 | Rust stage | float32 grid fill | bitwise; `coord_resolution` as the owner's |
| 40 | `RandomBrightness` | `intensity_augmentation.py:55` | 6 | Rust stage | elementwise product in the image dtype (`project::intensity_aug`) | bitwise given the owner's factors (float, complex, integers lifted to float32); draws by distribution |
| 41 | `RandomContrast` | `intensity_augmentation.py:81` | 6 | Rust stage | `kernels::math::reduce::mean` | 1e-5 float32 (torch cascades the mean in float32), 1e-12 float64; integer images raise torch's `mean()` error |
| 42 | `RandomRicianNoise` | `intensity_augmentation.py:108` | 6 | Rust stage | `rng` normal fields | 1 ulp given the owner's fields; complex and integer images refused |
| 43 | `RandomMotionBlur` | `intensity_augmentation.py:135` | 6 | Rust stage | the owner's float32 kernel (`masks::traj::linspace_f32` grid, transposed to `(W, H, D)`), `kernels::conv::dense` (new: dense 3-D correlation, zero padded, float64 sums) (`project::motion_blur`) | allclose within `2 (k^3 + 2) eps32 max|x|` given the owner's direction, worst measured 3.0e-8 max|x| at k = 3 (bound 6.9e-6) (owner: float32 `conv3d` sum of `k^3` products, its float32 weight sum, SLEEF `exp`); delta taps equal the owner's kernel; errors as the owner's (`conv3d`'s dtype errors for every dtype but float32, the `view` error of an even kernel, `linspace`'s for a negative one); `blur_kernel_size=0` refused by name (torch's error there depends on the input); direction drawn once per run from the scope root (owner: once per instance in `__init__`, `realistic_degradations.py:157`), by distribution |
| 44 | `JointKSpaceImageRotation` | `joint_rotation.py:144` | 6 | Rust stage | grid by `degrade::rotation_grid` (shared with `rigid_scaled`), `kernels::interp::grid_sample_2d` (zeros, `align_corners=False`), the roll done by sampling at the grid rolled with `kernels::math::pad::roll_maps` (same bytes as rolling the output); the images of one `(H, W)` sampled in one call (one grid and one set of taps per point), no permute for `D = 1`; no FFT (`project::joint_rotation`) | within `4 eps32 max(H, W) max|x|` given the owner's angle and shift (an ulp of the normalised float32 grid is `eps32 n / 2` pixels, times a slope of at most `2 max|x|`), worst measured 1.2 eps32 n max|x| (4.5e-5 at 320 x 320, 8.3e-5 at 640 x 512); the roll exact; float64 and complex128 rotated on a float32 grid (owner: float64 grid); labels interpolated bilinearly, as the owner; integer images raise the owner's `theta` error; float16/bfloat16 refused by name (owner samples on a half-precision grid, not reproduced); a negative SE2 `max_shift_px` raises torch's `random_` error; history as the owner's; draws by distribution (per-sample stream keyed as the owner's generator, salt = `seed`) |
| 45 | `OperatorConsistentAugmentation` | `operator_consistent_augmentation.py:102` | 6 | Rust stage | `kernels::fft::{fft2c, ifft2c}`, `coils::combine::sense_floor_threads` (the owner's floored SENSE combine), flips and rolls as index maps (`kernels::math::pad::roll_maps`, `stage::crop_pad::gathered`), coil noise by `kernels::linalg::mix` with the owner's Cholesky factor, `sample::layout::{join_pairs, split_pairs}` (`project::{operator_consistent, operator_sim}`); the transform only, `mount_at_chain_head` stays the builder's | k-space within `1e-6` of its peak given the owner's element and noise, worst measured 9.0e-8 (float32), 3.5e-16 (float64), float16 k-space computed in float32 and rounded once (measured 0); maps bitwise; magnitude maps bitwise from complex64 and 1 ulp from complex128 (torch's vectorised `abs` against `hypot`); stamp, refusals and messages as the owner's; maps or k-space of another canonical shape refused (owner broadcasts a singleton); a noise sampler other than `M4RawNoiseSampler` refused by name; draws by distribution |
| 46 | `RandomB0Distortion` | `realistic_degradations.py:72` | 6 | Rust stage | field by `kernels::interp::bicubic`, grid by `masks::traj::linspace_f32`, warp by `kernels::interp::grid_sample_3d` (`border`, `align_corners`), `kernels::math::permute`, `sample::layout::{split_pairs, join_pairs}` (`project::b0_distortion`) | bitwise given the owner's field, measured 0 (float32, complex64, labels warped too, as the owner's `intensity_only=False`); given its draws the field's mean is a float64 sum rounded once (owner: float32), bound `(log2(H W) + 4) eps32 max|d|` per voxel of slope plus one output rounding each side, worst measured 4.8e-7 on a 0.25-slope ramp (one float32 ulp of the output); the owner's field in Hz used as voxels (shifts of tens of voxels, `realistic_degradations.py:96-109`) is not reproduced: the shape is divided by its peak, so `|d| <= max_displacement` (REPIN.md, L9g); signed-integer and empty-axis errors as the owner's; float64, float16, complex128 (owner: double/half `grid_sample`) and unsigned images refused by name; draws by distribution |
| 47 | `ResolutionDegradation` | `resolution_degradation.py:49` | 6 | Rust stage | `kernels::fft::fft2c` in place with the bins outside `masks::rules::centred` zeroed (the owner's crop then pad), the `SliceProfile` stage (`project::resolution`) | low-pass within `2e-6 max|x|` float32 / `1e-12 max|x|` float64 given the owner's indices (the `KSpaceTruncation` precedent, not derived; worst measured 7.6e-8 / 2.3e-16 of max|x|), plus the slice profile's bound; a full window bitwise; stamp, history (the nested `SliceProfileTransform` entry first), `file_id` and key errors as the owner's; integer and half images refused by name (owner low-passes in complex64 and casts back); draws by distribution from `StageCtx::per_sample_stream`, keyed as the owner's `per_sample_generator` on `(run_seed, file_id, slice_index)`, so a sample draws the same on every pass |
| 48 | `SliceProfileTransform` | `slice_profile.py:100` | 6 | Rust stage | profile taps in float64 (`kernels::conv::pairwise_sum`, NumPy's order) rounded to float32; `kernels::conv::correlate1d_threads` (zero boundary); byte gather for the decimation (`project::slice_profile`) | blur at the rounding of torch's float32 `conv1d` (bound `K eps32 max\|x\|`, worst 1.5e-5 at `max\|x\|` 70, about 2e-7 relative; float64 images computed in float32 as the owner); decimation, stamps, refusals and messages as the owner's; the owner's float32 compute of a float64 image reproduced; complex (owner drops the imaginary part) and integer images refused by name |
| 49 | `SyntheticLesionTransform` | `synthetic_lesion.py:77` | 6 | Rust stage | closed-form SE/IR/GRE/DWI signal and normalisation (`kernels::bloch`); crude tissue tertiles (`kernels::select::quantile_torch`); blob and draws in `transforms::project::lesion`, `lesion_tissue` | allclose 1e-5 relative (libm vs SLEEF exp); float64 computed in float32; draws distribution-only, `given` injects; unknown `contrast_type` and non-numeric TR/TE/TI raise (owner: SE and defaults); subject `tissue_params` raises (not ported); plan options listed: its eight constructor parameters (`intensity_jitter` included: amplitude `1 + jitter * N(0,1)` per lesion, none drawn at 0, parity at 0, 0.1, 0.5 with the owner's draws injected); a draw with no `seed` outside a draw scope raises |
| 50 | `SyntheticMarkerTransform` | `synthetic_marker.py:27` | 6 | Rust stage | Gaussian dots, Philox stream keyed as the owner's generator (`project::marker`) | 1 float32 ulp given the owner's centres (libm `exp`); dots fixed per sample across passes (`StageCtx::per_sample_stream`); the peak is `kernels::select::peak_abs`, so a NaN input gives a NaN marker as the owner's `amax` (before: NaN dropped); owner's refusals |
| 51 | `PhaseShiftTransform` | `temporal_aug.py:31` | 6 | Rust stage | frame byte moves (`project::temporal`, no caller) | bitwise every dtype given the owner's draw; stamp as the owner's |
| 52 | `TemporalFlipTransform` | `temporal_aug.py:79` | 6 | Rust stage | frame byte moves (no caller) | bitwise every dtype given the owner's draw |
| 53 | `FrameDropoutTransform` | `temporal_aug.py:113` | 6 | Rust stage | frame byte moves (no caller) | bitwise every dtype given the owner's mask; frame-count mismatch raises `IndexError` |
| 54 | `HomomorphicBiasFieldDecomposition` | `homomorphic_bias_field.py:49` | 6 | Rust stage | the `k x k` Gaussian as two `kernels::conv::correlate1d_threads` passes in float64 (`project::homomorphic`) | allclose: torch's float32 `conv2d` sums `k^2` products in oneDNN's order, its `log` is SIMD (worst float32 5.7e-6 on log values up to 12, float64 1e-14); keys, messages as the owner's |
| 55 | `HomomorphicBiasFieldCorrection` | `homomorphic_bias_field.py:223` | 6 | Rust stage | same smoothing, per-channel foreground and centring (`project::homomorphic`) | allclose: as row 54 plus float32 channel sums (worst float32 7.2e-6 on the image, 1.8e-6 on the bias; float64 4.4e-14); keys, messages, refusals as the owner's; integer images refused by name |
| 56 | `PhaseResidualTransform` | `phase_residual.py:48` | 6 | planned | follows PR #4753 (owner fix, not yet on this stack): `project::phase_residual` reproduces the pre-fix owner and is not re-pinned until the fix lands; a guard (`project::phase_residual`): the owner's `avg_pool2d` receives a 5-D tensor for every 4-D image and raises (`phase_residual.py:92`, owner defect, checked on both backends), so the stage raises the same | error type and text equal on every dtype (complex, even/odd real channels, integers' `torch.complex` error); absent keys skipped |
| 57 | `HardwareUnwarp` | `hardware_unwarp.py:59` | 6 | Rust stage | the artefact is JSON, read and validated by the owner's constructor in the shell, which also builds the harmonic basis (SVD null space and QR are not unique, so it is not recomputed); per item the field, its fixed-point inverse (6 iterations, as the owner) and Jacobian in float64, the powers `p ** e` taken once per point evaluation (`project::hardware_field`), pull-back by `kernels::interp::grid_sample_3d` (border, `align_corners=True`) (`project::hardware_unwarp`); `chunk_size` is the unit of parallel work | image bitwise measured for float32 and complex64 (tolerance `1e-5 max|x|`), float64 and complex128 within `5e-6 max|x|`, worst measured 1.2e-6 (sampled on a float32 grid; owner: float64); displacement within `1e-6` of its peak, measured 1.1e-15; history, held-out and `chunk_size` refusals, missing-key, thin-axis and integer (`grid_sampler3d_cpu`) errors as the owner's; float16/bfloat16 refused by name (owner samples on a half-precision grid); bytes independent of `chunk_size` and thread count; no draws |
| 58 | `GraphEncodingTransform` | `graph_transform.py:21` | 6 | Rust stage | flat node rows per slice, `(D, N', 5)` [Re, Im, Kx, Ky, DCF] (`project::graph_encoding`), coordinates by `masks::traj::linspace_f32`; no kNN and no graph object (the model builds its own kNN) | bitwise without a subsample (float32, float64, complex, integers as float32 as torch promotes); a subsample above `max_nodes` draws distribution-only (Philox permutation keyed as the owner's per-sample generator); `max_nodes` and `k_neighbors` below 1 raise (owner checks nothing); half and bool k-space refused by name (not ported) |
| 59 | `SimulateULFFromQMaps` | `qmap_ulf_operator_transform.py:67` | 6 | Rust stage | the Cartesian branch of `DifferentiableULFForwardOperator`: power-law transport and Ernst signal by `degrade::Ernst` (shared with `field_contrast`), `kernels::fft::fft2c`, thermal normals from `rng`, readout tones by `degrade::{tone_table, add_tones}` (shared with `emi`), `|ifft2c|` (`project::{qmap_ulf, qmap_ulf_draws}`); operator constants (flip angle, thermal scale, EMI tones) read from the operator's signature in the shell | both renders within `1e-6` of their peak given the owner's normals and tone uniforms, worst measured 3.3e-7 (float32 maps) and 4.3e-7 (float64 maps) of the peak; float64 maps computed in float32 (owner: stage 1 in float64, narrowed to complex64 before the FFT); outputs new scalar images with the identity affine, as the owner; missing-map, T1-unit, `file_id`, complex and half-map errors as the owner's; GNL a no-op as the owner (no coefficients); `enable_maxwell` served where the operator's concomitant phase is exactly 0 (the transform's operator: `gz = 0`, no slice offset), any other refused by name; maps of different shapes refused by name; history as the owner's (no draw recorded); draws by distribution (per-sample stream keyed as the owner's generator), bytes independent of the thread count; plan options listed: the 17 operator options (`b0_source` included, parity at 0.3 to 7 T), while the torchio `include`, `exclude` and `copy` the shell takes stay refused by name (the stage does not read them) |
| 60 | `Sim2RankDegradationTransform` | `sim2rank_degradation.py:62` | 6 | Rust stage | `degrade::apply` (the registry, core and twin sources, unchanged); `transforms::project::sim2rank` lays out `(C, W, H, D)` as the canonical `(D, C, PE, RO)` and draws `(theta, master seed)` per sample | `gibbs` (no draws, FFT) against the owner with `(theta, master)` injected: within `FFT_RTOL` 1e-6 of the image's peak, float32 and complex64, both PE axes (the kernel is not bitwise to the owner here: native `degrade_into` differs from `apply_registry_axis` by 5e-7); `voxel_mm` from the image's affine spacing for every op that declares it (D64, D65 and the other voxel ops; `tests/unit/data/plane/project/test_sim2rank_voxel_mm.py`: D64 within `G_RTOL` 1e-5 and D65 within `PI_RTOL` 5e-4 of the owner given its injected kernel draws, `gradient_delay` within `FFT_RTOL`), a spacing that is not three positive sizes raising for every op as the owner's geometry does; planned and refused ops raise by name, at construction and on apply; `seeding` other than `per_sample` and `input_keys` raise by name (not yet served); float64 refused by name; native draws fixed per sample, equal in distribution only; applied draws not returned |
| 61 | `DigitalTwinDegradation` | `tio_physics.py:501` | 6 | Rust stage | the shell reads a plan off the owner's twin (`plane/project/digital_twin_plan.py`: each enabled stage at `_get_effective_cf`, the twin's levels, the scanner profile's field scale, readout bandwidth, chemical-shift pixels, fat fraction and shift model); `degrade::apply_plan` runs the stages; `transforms::project::digital_twin` reads `kspace_raw` else `kspace`, `ifft2c`, plan, `fft2c`, writes `input` and an absent `target`, and runs a padded `acquired_extent` slice at its native size (`TwinProvider._run`) | each stage within its op bound plus one `FFT_RTOL` (1e-6, the twin's k-space pair that the plan does not share; `b0_distortion` 4x) given the owner's torch draws, 3 scanner profiles; the stage equals the owner's layout, FFT round trip and unpad/pad within `FFT_RTOL` of the peak given the same twin call; draws: one master seed per sample keyed (run seed, file id, slice), no pass index, equal in distribution only; refused by name: `per_pass`/`unseeded` seeding, `degradation_only=False` (markers, coil-map RSS), `motion_composite`, non-rigid motion, registry axes in `progressive_degradations`, `noise_covariance` other than white, `multislice_2d`/`volume_3d` profiles, a mask axis other than the PE axis, `magic_angle` with markers, a crop or window of an acquisition, an undersampling twin on a padded slice |

Three chains on a subject of 16-coil `(16, 320, 320, 1)` complex64 `input` and `target`, maps,
magnitude maps and a 16x16 covariance, each call on a fresh subject with the default copy;
owner = `data/volumes` `Compose` of the owner classes. Median of 10 after 2 warm-ups, two runs,
i5-1145G7, one niced process per thread count (ms, owner / plane):

| chain | 1 thread | 4 threads |
|---|---|---|
| `CoilSubset(keep=8 of 16)` (full reference) | 43.7 / 21.0, 43.3 / 17.7 | 23.7 / 19.4, 23.2 / 18.8 |
| `EnsureSpatialConsistency`, `StampAcquiredExtent`, `CoilSubset(subset)`, `_SyncSubjectAttributes` | 36.7 / 12.7, 37.1 / 12.3 | 22.0 / 11.7, 22.5 / 10.8 |
| `CoilDropout(p=0.99, min_coils=4)`, `_SyncSubjectAttributes` | 37.2 / 11.3, 37.5 / 11.0 | 21.2 / 11.0, 21.3 / 12.7 |

The plane gains little from four threads: the per-call copy-on-write copy and its
materialisation are serial and were not profiled. Not measured: the cluster, file-backed subjects.

Rows 43, 46, 47 and the homomorphic correction on one `float32` `input` (`(1, 256, 256, 64)`;
homomorphic `(1, 256, 256, 160)`, kernel 31; B0 also `complex64`), a fresh subject per call,
native draws, owner = the `data/transforms` class. Median of 5 after 1 warm-up, i5-1145G7, one
niced child process per row, backend and thread count (`torch.set_num_threads` for the owner,
`RAYON_NUM_THREADS` for the plane); peak RSS is the child's `ru_maxrss`, about 0.95 GiB of it the
torch and torchio imports (ms owner / plane; MiB owner / plane):

| row | 1 thread | 4 threads | peak RSS |
|---|---|---|---|
| 43 `RandomMotionBlur(0.5, 5)` | 270.5 / 149.1 | 106.2 / 53.2 | 1314 / 952 |
| 46 `RandomB0Distortion` float32 | 302.5 / 136.9 | 208.8 / 136.8 | 1244 / 1017 |
| 46 `RandomB0Distortion` complex64 | 445.1 / 335.0 | 304.2 / 230.7 | 1340 / 1128 |
| 47 `ResolutionDegradation((0.5,))` | 138.5 / 76.0 | 70.2 / 91.2 | 1101 / 968 (1017 at 4) |
| `HomomorphicBiasFieldCorrection()` | 5527.4 / 520.0 | 1742.1 / 397.4 | 1885 / 1624 |

B0 float32 does not scale: one channel runs the plane-parallel sampler on one thread (fixed by
the trunk's row-parallel `grid_sample_3d` at the merge). Row 47 is slower at four threads than
at one; not profiled. Not measured: `kernels::interp::bilinear` and `SmartGeometric` alone,
`kernels::conv::dense` outside row 43, the cluster, other CPUs.

Shared owners the stages call (one implementation each): `kernels::fft::fft2c` (centred 2-D FFT
of `(N, H, W, D)` in place, also behind `degrade/kspace.rs`; `kernels/fft/tests_fft2c.rs` holds
it bitwise to the former permute path), `kernels::norm::{scale::patch_scale, robust}` (stage and
`kspace_scale` / `kspace_normalize_into` bindings), `kspace_scale::Domain::{parse, keep}`,
`masks::rules::{centred, expand_lines}` (`centred` also behind `coils::compress::band`, held to its former hand-written window for every `n, k <= 64`), `masks::traj::raster_into`,
`sample::cast::{real_to_complex, pairs_to_complex64}`, `sample::pyrepr::{shape, scalar_str}`.
`kernels::conv::dense::correlate3_zero_threads` (dense 3-D correlation, `RandomMotionBlur`);
`StageCtx::run_stream` (a draw fixed for the run, for a parameter an owner draws once per instance).
`KSpaceNormalization` still moves `(C, H, W, S)` to `(C, S, H, W)` before `image_scale`: the
owner's quantile reads that order and decimates by stride above 2^24 elements. Thread-count
equality of the threaded stages: `transforms/project/tests_threads.rs` (1 vs 4 threads, inputs
above `PAR_MIN_BYTES`).

## k-space masks (`masks/`, not wired)

Pure kernels on caller-owned u8 planes (`(h, w)`, phase-encode lines on the owner's `line_axis`).
Each geometry takes its random draws as arguments: given the owner's draws it is **bitwise** the
owner's mask (goldens record the draws by wrapping the torch/numpy RNG calls around the real
owners, `native/tests/goldens/gen_masks_golden*.py`). Without draws the native ones come from
`rng::Stream` (Philox, keyed by `(seed, index)`; sub-stream `4 index + slot`), equal to the owner
**in distribution only**: tests check the exact budget and ACS on every draw and a two-sample
chi-square of line frequencies against 2000 owner seeds. Python's `round` (half-even), `int`
(truncation) and slice clipping are reproduced (`rules.rs`); tied sort keys break by index.

`spectramr_io.masks` is the one module for every mask: it serves the native `_masks` namespace (the
`*_into` array API below, the Poisson and NUFFT-trajectory bindings that every build carries) and the
tensor API (`timestep_masks`, `cascade`, the acquired-line budget). `masks.backend(*devices, op=)` is
the one device check; the CUDA raises are `timestep` and `budget` (M6), `trajectory` (M7), `sle` and
`poisson` (M8). A trajectory request is one `masks::spec::Spec`; `masks::names` is the one registry
of family, line and trajectory names keyed by `(namespace, name)`.

Bindings: `mask_into` / `mask_batch_into` (registry families), `line_mask_into` (MaskGenerator and
loader lines), `trajectory_bins` / `trajectory_mask_into`, `sle_traces` / `sle_budget_mask_into`,
`rep_pair_1d_into`, `rep_grid_2d_into`, `rep_trajectory_m1_into`, `rep_m2_2d_into`,
`first_drop_into`. GIL released; unknown family, kind, draw key or parameter raises.

| # | inventory row | Rust | parity |
|---|---|---|---|
| 1 | `nested` | `Family::Nested`, `points::nested` | bitwise given `perm` |
| 2 | `density_nested` | `Family::DensityNested`, `lines::density_nested` | bitwise given `ranking` |
| 3 | `linear` | `Family::Linear`, `points::linear` | bitwise given `perm` |
| 4 | `radial`, `golden_angle` | `Family::Trajectory` (`traj_family.rs`: `Sweep::Radial`), `traj::golden_radial_ordering`, `rank::Ladder` | every rung bitwise given the owner's bins (`ranking`: the flat bin of each sample); no draw, so the native ordering differs only where libm and SLEEF `cos`/`sin` move a sample across a bin edge (`NATIVE_AGREEMENT` in `test_masks_families.py`); the owner's unreachable-ladder refusals are raised at the same rungs |
| 5 | `variable_density` | `Family::VariableDensity`, `points::variable_density` | bitwise given `ranking` |
| 6 | `fractional_variable_density` | same family (subclass differs in schedule only) | bitwise given `ranking` |
| 7 | `spiral` | `Family::Trajectory` (`Sweep::Spiral`), `traj::golden_spiral_ordering`, `rank::Ladder` | as row 4 |
| 8 | `random_cartesian` | `Family::RandomCartesian`, `points::random_cartesian` | bitwise given `ranking` |
| 9 | `poisson_disk` (accelerator family) | `Family::PoissonDisk`, `poisson_disk::{master, mask}` | bitwise given `ranking` (the owner's master pattern, flat) and `budget`; the native throw draws its candidates from the stream, equal to NumPy's `integers` in distribution only, with the owner's exact budget and nesting. `max_radius_fraction` (stored, never read by the owner) is refused by name |
| 9b | `multi_mask` | `Family::MultiMask` (a `uniform_cartesian` along `y` at even timesteps, `x` at odd) | bitwise given `perm`, `budget`; `line_axis` and `mask_direction` are refused, as the owner does |
| 9c | static `radial` / `spiral` / `golden_angle` (`MaskGenerator.generate_mask`) | `masks.static_mask`: `int(H / R)` spokes (optional `golden_angle`) or `max(1, int(48 / R))` arms from `masks::traj` through `nufft_trajectory`, rastered with the owner's float32 expressions on the trajectory's device | bitwise the owner's on CPU (`masks_static_golden.npz`, 54 planes and accelerations); CUDA the same bytes by the same expressions; any other type, `golden_angle` on a spiral, an acceleration leaving no spoke and a non-plane shape are refused by name |
| 10 | `uniform_cartesian`, `equispaced` | `Family::UniformCartesian`, `lines::uniform_cartesian` | bitwise given `perm`, `budget` |
| 11 | `variable_density_cava`, VD 1-D, VD 2-D Gaussian | `Family::{Cava, VdCartesian1d, Vd2dGaussian}`, `lines::vd_cartesian_1d`, `points::{cava, vd_2d_gaussian}` | bitwise given `ranking`, `budget` |
| 12 | CAVA helper | `family_draw::cava_order`, `points::patch_ranked` | bitwise |
| 13 | `learned_pattern` | `Family::LearnedPattern` (`masks::learned`) | the `pattern_path` file (`.npy`/`.npz`, torch's legacy `nearest` resize); missing option, missing file, `.pt`/`.pth` and bad shapes raise naming the path; the owner's silent centre-patch fallback is not ported (REPIN.md, L9g) |
| 14 | `low_pass` | `Family::LowPass` | bitwise |
| 15 | budget helper | `rank::ensure_budget`, `rules::budget` | bitwise given `budget` |
| 16 | `ColdDiffusionAccelerator` | dispatch stays Python; nesting via `rank::first_drop` | first-drop map bitwise |
| 17 | `first_drop` | `rank::first_drop` (`first_drop_into`) | bitwise |
| 18 | trajectory helpers | `traj::{rotated, bin_indices, raster_into}`, `rank::Ladder` | as row 4 |
| 19 | `KSpaceAccelerator` base | `rules::{center_patch, acs_lines, radius_grid}` | bitwise |
| 20 | `MaskGenerator` | dispatch stays Python; kernels rows 21-29 | — |
| 21 | cartesian peripheral, line, equispaced | `LinePlan::{peripheral, cartesian_lines, equispaced}` | bitwise given `lines` |
| 22 | gaussian, random, variable_density generators | `LinePlan::{gaussian, random, variable_density}`, `line_draw::random_gap_lines` | bitwise given `lines` / `shuffled`, `extra` |
| 23 | PDF helpers | `line_sets::{gaussian_weights, variable_density_weights, linspace_pm1}` | bitwise (through the masks) |
| 24 | `variable_density_poisson_disc` (Python) | `masks::poisson` | not ported here: already native |
| 25 | `poisson_disc_native_philox` | `masks::poisson` | already native |
| 26 | `poisson_backend` selector | — | not ported: a Python selector |
| 27 | `sle_kappa` | `sle::{traces, raster, budget_mask}` | traces atol 2e-6 (complex sqrt order); budget mask bitwise given traces |
| 28 | trajectory raster | `traj::{bin_indices, raster_into}` | bitwise given coordinates |
| 29 | `TrajectoryFactory` | `traj::{radial, spiral, linspace_f32}` | coordinates to SLEEF tolerance (row 4) |
| 30 | `PhysicsInformedMasking` loader patterns | `LinePlan::loader`; `sle_kappa` via row 27 | bitwise given `chosen` |
| 31 | `kwarg_vocabulary` | — | not ported: configuration, stays Python |
| 32 | ranking, schedule, timestep_inverse, center_floor | `rank`, `rules::center_patch` | ranking/centre bitwise; schedule and inverse not ported: scalar arithmetic, kernels take the resolved fraction |
| 33 | complementary rep mask patterns | `rep::{pair_1d, grid_2d, trajectory_m1, count_2d, m2_2d}` | 1-D bitwise; 2-D M2 bitwise, M1 >= 99 % (row 4) |
| 34 | `dc_mask` | — | not ported: a channel-layout rule inside model layers, not a mask |
| 35 | `MaskType` enums and specs | — | not ported: configuration, stays Python |

## Normalization (`kernels/norm/`, not wired)

One elementwise pass (`map::apply`, a `Step` sequence of Sub/Div/Mul/Add/Clamp/ClipF64) behind
both vocabularies: `transforms/intensity.rs` (`znorm`, torchio `ZNormalization`) and
`transforms/rescale.rs` (`RescaleIntensity`) now delegate to it with unchanged signatures. Every
`*_into` returns the statistics it used. Bindings: `zscore_into`, `minmax_into`,
`percentile_into`, `kspace_normalize_into`, `kspace_denormalize_into`, `kspace_scale`.

`percentile_into`, `kspace_normalize_into` and `kspace_denormalize_into` (`norm:percentile`,
`norm:kspace_normalize`, `norm:kspace_denormalize`, CPU and CUDA) take float32, float64,
complex64 and complex128. The scale is float32 for every dtype, because the owners take
`torch.quantile` of `magnitude.float()`; a float64 magnitude is rounded to float32 once and the
scale divides the data as its exact float64 value. Complex data by a real scalar is torch's
complex arithmetic on `v + 0i` (`map::CStep`): the divide is `c10::complex`'s, so a non-finite
part reaches its partner and a zero part takes torch's sign, where scaling each part alone would
not. On complex data `clamp` raises, as `torch.clamp` does, and a shifted `out_range` (clamp off)
scales both parts by `hi - lo` and adds `lo` to the real part only, as `normalize_percentile`
computes it. An `*_into` output must be C-contiguous: the binding refuses any other layout, and
`dispatch.empty_out` allocates every entry's output.

| # | inventory row | Rust | parity |
|---|---|---|---|
| 1 | `NormalizationStrategy` enum and aliases | — | not ported: configuration |
| 2 | `normalize_percentile` | `norm::{quantile_scale, divide}` | bitwise (output and float32 scale), all four dtypes; complex `out_range` as above |
| 3 | `denormalize_percentile` | `kspace_denormalize_into` (`Step::Mul`, complex `CStep::Mul`) | bitwise |
| 4 | `normalize_zscore` | `norm::zscore` (`eps = Some`) | output within 8 eps of its range, stats 4 eps (float64 accumulation) |
| 5 | `normalize_minmax` | `norm::minmax` | bitwise; constant input returned unchanged |
| 6 | `normalize_tensor` dispatcher | — | not ported: dispatch over rows 2, 4, 5 |
| 7 | `compute_magnitude` | `magnitude_threads`, `stats::stacked_magnitude`, `Unary::Abs` | within one ulp, not bitwise: torch's CPU float32 `sqrt` is not correctly rounded (bits 1059425356 give 1062067552, IEEE 1062067553) and its complex128 `abs` is not IEEE `hypot`, while the native library rounds correctly; layout given explicitly (`pairs`). Owner decision: the owner pairs any real tensor with an even first dim as Re/Im, a multi-channel magnitude image included (reached from `ImageNormalizationTransform`) |
| 8 | `compress_kspace_log` / `decompress_kspace_log` | `map::log_rescale` | 4 ulp (libm against SLEEF, then a divide and two products) |
| 9 | `compress_magnitude_log` / `decompress_magnitude_log` | existing `unary_into` (`log1p`; `clamp` then `expm1`) | 1 ulp; no new binding |
| 10 | `_log_magnitude_rescale` | `map::log_rescale` | as row 8 |
| 11 | `kspace_image_domain_scale` | `scale::image_scale` (`Keep::All`) | rtol 1e-5 (FFT) |
| 12 | `normalize_kspace_robust` | `kspace_normalize_into` | 4 ulp (bitwise without log), all four dtypes; a caller's scale read as float32 |
| 13 | `denormalize_kspace_robust` | `kspace_denormalize_into` | 4 ulp (bitwise without log), all four dtypes |
| 14 | `acs_band_rows` / `acs_window` | `masks::rules::{acs_lines (RoundOnDc), acs_window}` | bitwise |
| 15 | the four scale domains | `kspace_scale` (`stats::crop2`, `Keep::{All, Rows, Cols, Window}`) | `kspace` bitwise; others rtol 1e-5 |
| 16 | `_read_declared_knobs` | — | not ported: configuration |
| 17 | `KSpaceNormalizationSpec` | — | not ported: a frozen spec; kernels take its fields |
| 18 | `loader_normalization` | — | not ported: provenance classification |
| 19 | `ImageNormalizationSpec` / `resolve_image_normalization` | — | not ported: configuration |
| 20 | `ImageNormalizationTransform` | — | stage belongs to the transform chain (other agent); kernels rows 2, 4, 5 |
| 21 | `NormalizationPlan` | — | not ported: the decider stays Python |
| 22 | `ZNormalization`, `RescaleIntensity` | `transforms::{intensity::znorm, rescale::rescale}` on `norm::{zscore, map}` | unchanged (existing parity tests) |

### Throughput (masks and normalization vs the Python owners)

Median of 20 calls after 3 warm-ups, run twice (ranges span both runs), this host (AVX-512),
torch threads = native threads. Times in ms.

| case | threads | owner | native | native / owner speed |
|---|---|---|---|---|
| random_cartesian 320^2, fresh draw | 1 | 6.64-6.66 | 3.90-3.91 | 1.7x |
| | 4 | 6.99-7.02 | 3.86 | 1.8x |
| variable_density 2-D 320^2, fresh draw | 1 | 7.04-7.07 | 5.16-5.17 | 1.4x |
| | 4 | 7.21-7.85 | 5.17-5.18 | 1.4-1.5x |
| variable_density, owner's cached ranking | 1 / 4 | 0.17 / 0.23 | (no cache) | owner faster |
| golden radial 320^2, ordering + ladder | 1 | 18.0-18.2 | 3.81-3.87 | 4.7x |
| | 4 | 8.97-9.36 | 3.88-3.90 | 2.3-2.4x |
| golden radial, owner's cached ladder | 1 / 4 | 0.06 / 0.02 | (no cache) | owner faster |
| random_cartesian 16 x 320^2 batch | 1 | 106.7-108.2 | 61.7-65.9 | 1.6-1.8x |
| | 4 | 112.4-112.9 | 17.9-18.2 | 6.2x |
| zscore 16x320^2 f32 | 1 | 3.32-5.68 | 2.80-2.81 | 1.2-2.0x |
| | 4 | 1.70 | 1.08-1.09 | 1.6x |
| percentile (q 0.99, clamp) 16x320^2 f32 (owner pairs it as 8 Re/Im planes; native given `pairs`) | 1 | 4.96-8.35 | 5.27-6.15 (was 7.83-7.98) | **0.94-1.36x** |
| | 4 | 4.11-4.20 | 2.91-3.00 (was 6.32-6.37) | 1.4x |
| percentile (q 0.99, clamp) 15x320^2 f32, plain `abs` | 1 | 4.73-7.56 | 6.26-6.28 (was 10.9) | **0.76-1.21x** |
| | 4 | 4.25-4.29 | 3.52-3.54 (was 9.45-9.52) | 1.2x |
| `RescaleIntensity` percentiles (0.5, 99.5) 16x320^2 f32 (`plane_rescale`, its default threads) | 1 | 9.88-11.3 | 8.33-8.42 | 1.2-1.35x |
| | 4 | 8.81-8.93 | 8.43 | 1.04-1.06x |
| kspace robust (q 0.99) 16x320^2 c64 | 1 | 12.0-12.5 | 6.17-6.21 (was 10.6-10.8) | 1.9-2.0x |
| | 4 | 8.09-8.26 | 3.50-5.30 (was 9.93-9.95) | 1.5-2.4x |
| kspace robust + log 16x320^2 c64 | 1 | 37.2-37.7 | 24.7-24.9 (was 29.0-29.2) | 1.5x |
| | 4 | 19.7-20.2 | 9.58-10.4 (was 16.2-16.4) | 1.9-2.1x |

Where native is slower: (1) the two percentile rows on one thread when the owner runs in its fast
mode (its single-thread time is bimodal, 4.7-5.0 or 7.5-8.3 ms between runs). The scale no longer
copies: `quantile_torch_threads` brackets the two ranks from a sample and selects only the elements
between them, one threaded read, bitwise the copying select at any thread count (was: a copy and a
single-thread radix select). On 15x320^2 the select alone is 2.19 ms against the owner's
`robust_quantile(host_select=True)` 3.02 ms; the rest of the native row is the magnitude pass and
the clamped divide. (2) The owners cache a ranking or ladder per shape, and the native kernels are
pure, so a cached owner call beats a native fresh draw; a caller can cache `trajectory_bins`
the same way. "Per-slice max" has no normalization owner under `src/spectramr/data/` (an
`abs().max()` / `amax` grep finds only the synthetic marker, spike artefacts and `inspect`); the
k-space robust rows stand in for it. Owner single-thread times moved between runs (ranges shown).

## Coil operations (`coils/`, `kernels/linalg/`, not wired)

Pure kernels on caller-owned outputs (inventory section 6); the transform layer keeps the
decisions. One float64 Gram (`linalg::gram`, fixed 2048-column leaves, bitwise at any thread
count), one Hermitian eigensolver (`linalg::Eigh`: Householder to a real tridiagonal, implicit QL;
the first component of every vector real, as LAPACK `zheevd`), one coil mix (`linalg::mix`,
`y = M x` in the data dtype) serve the noise covariance, whitening, compression and ESPIRiT.
Bindings: `coil_dropout_keep_into`, `coil_subset_keep_into`, `d50_dead_into`, `zero_coils_into`,
`mask_covariance_into`, `unit_coil_rss_into`, `sense_combine_into`, `fit_coil_bases_into`,
`apply_coil_bases_into`, `espirit_maps_into`, `eigh_into`, `coil_gram_into`, `coil_mix_into`,
`zca_whitener_into`; RSS reuses the existing `rss_into`. GIL released, overlap refused.

D64 and D65 (inventory rows 64, 65) add three kernels: `linalg::inv` (the inverse of a small
complex128 matrix, single and batched, binding `linalg_inv_batch`, against `torch.linalg.inv` within
`64 n eps cond`), `coils::alias` (alias-set gather and scatter along PE) with `coils::sense` (g-factor
and unfolding per set, float64), and `coils::maps_seeded` (the owner's seeded smooth maps in its
float32 order). Measured on one compute node, 4 slices of 8 coils at 256 x 256, median of 5, ms per
slice (owner on one torch thread; plane threads as stated): D64 69.1 owner, 36.1 plane at 1 thread,
12.6 at 4; D65 116.9 owner, 75.7 plane at 1 thread, 25.9 at 4.

| # | inventory row / owner | Rust | parity (worst measured) |
|---|---|---|---|
| 1 | `CoilDropout` keep set (`coil_subset.py:150`) | `dropout::dropout_keep_from` (owner's draws), `dropout_keep_stream` (`rng::Stream`) | bitwise given the draws; stream draws by distribution (fire rate) |
| 2 | `CoilSubset` keep set | `dropout::subset_keep` | bitwise |
| 3 | coil zeroing, `coil_keep`, Σ mask | `apply::{zero_coils_threads (ZeroRule::Multiply), mask_covariance}` | bitwise, NaN/inf/−0 included |
| 4 | Sim2Rank D50 `coil_dropout` (`receive_adc.py:181`) | `dropout::{d50_n_drop, d50_dead_from, d50_dead_stream}`, `ZeroRule::Select` | `full` bitwise given the uniforms; `partial` through `fftc_into`: un-dropped coils bitwise, dropped 2e-6 rel |
| 5 | `unit_coil_rss` (maps after a drop) | `combine::unit_coil_rss_threads` on `rss_eps_threads` | 2 ulp (torch's outer sum orders its last `post % (4 x vector width)` columns differently) |
| 6 | `CoilCombineTransform` RSS / `rss_image` steps | existing `rss_into` | bitwise; `rss_per_channel` and `channel_groups` 1 ulp. Owner decision: `_rss_combine` (`kspace_coil_transforms.py:346`) gives `fft2c` a real RSS, and `_to_complex` (`fft_ops.py:69`) reads an even slice count as Re/Im pairs, so D = 2 returns one channel |
| 7 | `CoilCombineTransform` `sense` step (`sum conj(S) x / (sum abs(S)^2 + eps)`, no solve) | `combine::sense_threads` | bitwise |
| 8 | noise covariance (`m4raw_noise._coil_covariance`) | `linalg::gram` (masked, pooled) | 1e-14 rel (float64 owner) |
| 9 | `CoilWhitening` whitener (`coil_basis.zca_whitener`, `coil_whitening._Basis`) | `linalg::zca` | 2 float32 ulp of `max abs(W)`; condition 1e-12 rel; refusals and messages the owner's |
| 10 | whitening apply (`whiten_coils`) | `linalg::mix` | 1e-6 rel (float32 coil sum, both sides) |
| 11 | SVD compression fit (`fit_svd_bases`, `svd` and `eigh`, calibration band, interleaved) | `compress::fit_bases_threads` | basis 2.4e-5 (bound 5e-5: the owner fits in complex64) after one sign (eigh) / phase (svd) per vector; projector likewise; energy per virtual coil 1e-5 |
| 12 | SVD compression apply (`apply_svd_bases`) | `compress::apply_bases_threads` (`mix` with `B^H`) | 5e-5 rel given aligned bases |
| 13 | ESPIRiT maps (`estimate_csm_espirit`, `espirit_sensitivity.py`) | `espirit::espirit_threads` | 1e-4 abs on unit-norm maps |
| 14 | Cholesky noise factor (`coil_noise_model.coil_noise_factor`) | — | not ported: SSDU noise injection, not the data layer; the data-layer whitener is ZCA (row 9) |
| 15 | `coil_plan` resolver, layout mode table, `ComplexToReal` | — | not ported: configuration / layout only |
| 16 | `estimate_csm_espirit(return_subspace=True)` (null projector, two leading eigenvalues) | — | not ported; the per-pixel `Eigh` already has them |
| 17 | the k-space RSS chain (`ifft2c`, coil RSS, `fft2c` of the real RSS) of `CoilCombineTransform` `rss` and the fastMRI coil modes | `kspace::{coil_rss, rss_to_kspace, kspace_rss}` on `kernels::fft::fft2c`, the one owner the stage (`transforms/project/combine.rs`) and the dataset (`datasets/coil.rs`, `coil_plan.rs`) call | as row 6; the even-slice rule of row 6 is one `Pairing` argument (`slice_interleave`, the owner's, or `zero_imag`) |

Phase and sign: a singular vector is defined up to a unit factor. Native vectors have their first
component above `1e-12 max abs(v)` real and positive (`linalg::fix_phase`). LAPACK's `eigh` vectors
have a real first component of unspecified sign, so the eigh basis matches the owner's up to one
sign per vector; `svd` (`gesdd`) states no convention, so up to one phase. `B B^H` and the
compressed energy do not depend on it. ESPIRiT maps are phase-referenced to a coil by both
implementations, so they compare elementwise.

Peak memory beyond the output: the Gram leaves (`S x ceil(N / 2048) x C (C + 1) / 2` complex128,
1.7 MB for 16 slices of 16 coils at 320^2); `Eigh` `n^2 + 3 n` complex128; whitening and
compression `(C + K) x 64` complex values per thread. ESPIRiT holds
`A^T` (`k^2 C x patches`), `P` (`(k^2 C)^2` complex128, 5.3 MB at 16 coils, kernel 6), the
correlation and a pixel-major copy of the output; the owner holds a `(keep, C, H, W)` image stack
and the `(H W, C, C)` Gram (about 1 GB at 16 coils, 320^2, 100 kept vectors, complex64).

### Throughput (coil kernels vs the Python owners)

Median of 20 calls after 3 warm-ups, run twice (ranges span both runs), this host (AVX-512), torch
threads = native threads (`threads=`; `RAYON_NUM_THREADS` for `rss_into`, one process per count).
Synthetic rank-8 data plus noise, complex64. Times in ms. ESPIRiT: median of 5 after 1 warm-up, one
run, default settings (kernel 6, ACS 24, 48 vectors kept), max abs error against the owner 1.1e-5.

| case | threads | owner | native | native / owner speed |
|---|---|---|---|---|
| compression fit 16 -> 8 coils, 16 x 16 x 320^2 (`fit_svd_bases`, svd) | 1 | 1403-1411 | 214 | 6.6x |
| | 4 | 927-933 | 64 | 14.5x |
| compression apply 16 -> 8 (`apply_svd_bases`) | 1 | 45.8-46.2 | 44.7-45.9 | 1.0x |
| | 4 | 24.7-24.9 | 16.6 | 1.5x |
| whitener fit (`zca_whitener`, 16 x 16) | 1 | 0.12 | 0.035 | 3.4x |
| | 4 | 0.15 | 0.04 | 3.6x |
| whitening apply 16 x 320^2 (`whiten_coils`) | 1 | 2.25-2.27 | 4.85-5.04 | **0.45x (slower)** |
| | 4 | 1.73-2.00 | 1.74-1.77 | 0.97-1.15x |
| RSS 16 x 320^2 (`sqrt(sum abs(x)^2)`) | 1 | 7.19-7.20 | 1.31-1.40 | 5.1-5.5x |
| | 4 | 2.94-4.30 | 0.69 | 4.3-6.2x |
| ESPIRiT maps 8 x 128^2 (`estimate_csm_espirit`) | 1 | 201 | 167 | 1.2x |
| | 4 | 149 | 115 | 1.3x |

Where native is slower: whitening on one thread. The owner is one MKL `cgemm`
(16 x 16 by 16 x 102400, about 47 GFLOP/s); `linalg::mix` blocks 4 outputs by 16 columns in
registers in the data dtype with no FMA (so the sum order is fixed and thread-independent) and
reaches about half of that. Blocking it cut the single-thread time from 9.0 ms to 4.9 ms; on four
threads it is level.

## Sim2Rank degradations (`degrade/`, not wired)

Owner ruling (2026-12-05): the loader's degradations are Rust; the torch owners stay only for
GPU and in-model callers (digital twin, one training strategy, one generator, the Sim2Rank
metric tools), each tied to its Rust twin by a parity test. One entry point, `degrade::apply`
(binding `degrade_into`), mirrors `apply_registry_axis` for the three loader sources of
`data/transforms/sim2rank_sources.py`: name → kernel, θ clamped as the owner clamps it
(`max(0, min(1, θ))`, so NaN is 1), the per-call seed `derive_seed(master, "degradation_axis",
(scope,))` with scope `axis`, `core_library/<axis>` or `twin_native/<axis>`, then the output in the
input's domain (`match_input_domain` for the registry, `real_input_domain` for the others). Input
is the loader's canonical `(slices, C, PE, RO)`, complex64 or float32: a 4-D tensor is
`SLICE_2D`, the only mode the loader binder accepts; a zero dimension raises. `respiratory_motion` refuses `n_states` above 2^52 (native only: the owner would allocate per state). An unknown name raises `KeyError`; a known
name not yet ported raises `NotImplementedError` naming its planned family; the five refused
pairs raise `ValueError` with the owner's reason. Scanner profiles (`condition`) are not taken:
the loader binder never passes one.

Draws: a kernel takes its random numbers as arguments. `degrade_into(..., draws={...})` injects
the owner's recorded torch draws (parity); without them they come from `rng::Stream` keyed by the
call's seed, sample `b` at its own counter offset, so a sample's draw does not depend on the batch
or the thread count. The seed does not depend on θ, so every op whose corruption scales one draw
by θ is nested in θ with native draws as with the owner's.

Inputs: what an owner takes as a kernel kwarg besides `x` and its options arrives through
`degrade_into(..., inputs={...})` (`degrade/inputs.rs`, one mechanism): the geometry's
`voxel_mm`, a subject image (`vessel_map`; `qmaps` as a dict of maps), or a caller's array
(`coil_covariance`, `fat_fraction_map`). An op declares the names it reads; any other raises.
`voxel_mm` is required by every op whose owner takes it (a test checks the set against the registry):
`None` states the geometry has none (the owners' unit voxel), and a missing key raises, so a
loader geometry's voxel size is never taken as 1 mm. The Sim2Rank stage builds `voxel_mm` from
the image's affine spacing as the owner (`sim2rank_degradation.py:203`), passes it to every op that
declares it, and raises on a spacing that is not three positive sizes; it serves no other input
(`input_keys` raises). Read today:

| input | op | owner | shape |
|---|---|---|---|
| `voxel_mm` | every op whose owner is a `VoxelSliceKernel` (`spec.py:126`): read by respiratory_motion, local_intermittent_motion, mechanical_vibration, b1_transmit (`None` is the per-FOV grid, not the unit voxel), dielectric_b1, metal_artifact; required and unread (as the owner) by b0_drift, gradient_delay | the loader geometry | `(slice, pe, ro)` mm, or `None` |
| `vessel_map` | flow_ghosts | `flow_vessels.resolve_vessels` | rank 4, broadcast, clamped to [0, 1] |
| `coil_covariance` | correlated_coil_noise | `receive_noise.coil_noise_factor` | `C x C` Hermitian PD, any units |
| `fat_fraction_map` | chemical_shift | `kspace_phase.simulate_chemical_shift` | broadcast to the input |
| `kappa_map` | b1_transmit | `transmit.b1_transmit_volume` (`lift_maps`) | rank 4 as the input; 5-D with a slice axis of 1; rank <= 3 against `(1, H, W)` |

`external_b0_field` is refused on b0 and b0_geometric_distortion: neither owner delegate
(`slice2d/fields.py:187` `_delegate_b0`, `:198` `_delegate_b0_geometric`) forwards it and their
`**kw` drops it, so both registry ops always run the synthetic field (an owner defect; serving it
natively would not be the owner's result).
`coil_covariance` given as an `axis_kwargs` list must move to `inputs` at the switch.

Pooled statistics: the core library's `gaussian_noise` and `rician_noise` take σ from the std of
the whole call's magnitude and `contrast` its mean over the whole call (`simulator.py:92`, `:288`),
so one slice's degradation depends on the other slices in the call. `degrade_into(...,
pool="call" | "sample")` makes that a stated choice for these three ops: `"call"` is the owner's
(parity runs it), `"sample"` takes each sample's own statistic. It has no default (a missing
`pool` raises) and is refused on every other op.

Port families: (i) noise and signal level, (ii) k-space lines and sampling, (iii) motion and
phase errors, (iv) field effects, (v) coil and receive, (vi) geometry (resampling), (vii)
sequence, contrast and reconstruction, (tw) twin stages. Domain `k`: the op acts on `fft2c(x)`
and returns `ifft2c`; `img`: on the image. No op of the three sources needs a network or a
gradient (no `nn.Module`, no `requires_grad` under `degradations/`); "subject input" rows need a
map the loader must supply (`input_keys`), "multicoil" rows need C > 1. RNG: `gen` is the
per-call `torch.Generator`, `ctl` its control stream (`seed + 0x5EED`), `global` a
`rng_scope`-seeded global generator.

| # | source | op (code) | fam | domain | primitives | owner draws | status |
|---|---|---|---|---|---|---|---|
| 1 | registry | complex_gaussian (D1) | i | k | per-sample RMS, complex normals (unitary: added in image space) | gen: 2 x N normals per sample | ported |
| 2 | registry | rician (D2) | i | img | per-sample p99 (`quantile_torch_threads`), normals, polar re-attach | gen: 2 x N normals per sample | ported |
| 3 | registry | emi (D32) | ii | k | FFT, readout tones (`J` per line, per-coil phase), per-sample RMS | gen: 2 J uniforms per call, H J + C J per sample | ported |
| 4 | registry | cartesian_undersamp (D3) | ii | k | FFT, 0/1 line mask (`kspace::scale`), `masks::rules::py_round` | gen: one permutation per call | ported |
| 5 | registry | vd_undersamp (D4) | ii | k | FFT, VD 2-D Bernoulli, float32 bisection for the scale, 5 x 5 DC block | gen: H W uniforms per call | ported |
| 6 | registry | vd_cartesian (D4b) | ii | k | FFT, D3's band and count, weighted outer order (`Stream::sample_weighted_into`); not `masks::vd_cartesian_1d`'s rule | gen: `multinomial`, one per call | ported |
| 7 | registry | radial_undersamp (D5) | ii | k | FFT, golden-angle spoke cover (`degrade/spokes.rs::spoke_cover`, not `masks::traj::radial`) | gen: 1 uniform per call | ported |
| 8 | registry | rigid_motion (D6) | iii | k | FFT, `kernels::interp::grid_sample` (zeros, align_corners false) per pose, per-line pose gather, `kspace::ramp`; rotation `rotation_scale θ` (0.1 here, the twin's `max_rotation motion_severity` for its motion stage) | gen: 2 H + min(8, H) uniforms per sample | ported |
| 9 | registry | pulsatile_motion (D7) | iii | k | FFT, `kernels::interp::grid_sample` (border, align_corners true) per used bin, per-line bin gather | gen: 1 uniform per call | ported |
| 10 | registry | translation_drift (D29) | iii | k | FFT, readout phase ramp per line (`kspace::ramp`) | none | ported |
| 11 | registry | sudden_motion (D30) | iii | k | as 10 | none | ported |
| 12 | registry | random_motion (D31) | iii | k | as 10 | gen: H uniforms per call | ported |
| 13 | registry | nyquist_ghost (D8) | ii | k | FFT, odd-line phase (`kspace::scale`); not torchio's ghosting | none | ported |
| 14 | registry | gibbs (D9) | ii | k | FFT, radial truncation (`kspace::scale`, per point) | none | ported |
| 15 | registry | b0 (D10) | iv | img | polynomial field map (`degrade/field_maps.rs::poly2`), phase + dropout | gen: 6 normals per sample | ported |
| 16 | registry | b0_geometric_distortion (D10b) | iv | img | `poly2` field + `kernels::interp::bicubic` perturbation, `grid_sample_2d` (border, align_corners true) (`degrade/geometric.rs`) | global: 6 + h w normals per sample | ported |
| 17 | registry | bias (D11) | i | img | smooth log field (`cos`, `exp`), `linspace` | gen: 4 uniforms per sample | ported |
| 18 | registry | t2star_blur (D12) | ii | k | FFT, exponential readout window | none | ported |
| 19 | registry | slice_pve (D13) | vii | k | FFT, readout Gaussian per column (`kspace::through_kspace_unless_one`, `windows.rs`) | none | ported |
| 20 | registry | eddy (D14) | iii | k | FFT, per-line phase per sample | global: 2 normals per sample | ported |
| 21 | registry | spike (D15) | ii | k | FFT, Bernoulli hits shared by coils, Box-Muller values (`interference::spike_noise`; not torchio's `Spike`) | global: n + 2Cn uniforms per sample | ported |
| 22 | registry | chemical_shift (D16) | iv | k | FFT, water + shifted fat per kx (`kspace::ramp`, `degrade/chemical.rs`); scalar fat fraction only | none | ported |
| 23 | registry | susceptibility (D17) | iv | img | `bicubic` χ map, dipole kernel through an FFT pair, phase + dropout (`degrade/dipole.rs`) | gen: (H//16+1)(W//16+1) normals per sample | ported |
| 24 | registry | coil_miscal (D18) | iv | img | smooth ratio map (`cos`), torch `linspace` (`masks::traj::linspace_f32`) | gen: 12 uniforms per sample | ported |
| 25 | registry | geometric_warp (D20) | vi | img | Fourier-mode displacement on torch `linspace`, `grid_sample` (border, align_corners true) of the complex image (`degrade/geowarp.rs`) | gen: `3 n_modes` uniforms per call | ported |
| 26 | registry | gradient_nonlinearity (D21) | vi | img | cubic polynomial grid, `grid_sample_2d` (border, align_corners true) (`geowarp.rs`) | global: 20 normals per call | ported |
| 27 | registry | magic_angle (D22) | iv | img | object support (`degrade/support.rs`), collagen ellipses on its float64 CDF, T2 gain (`degrade/magic.rs`); `foreground_mask` input | global: 194 uniforms per sample | ported |
| 28 | registry | concomitant_phase (D23) | iii | img | quadratic phase map, torch `linspace` | none | ported |
| 29 | registry | partial_fourier (D24) | ii | k | FFT, last lines zeroed (`kspace::scale`); `ky` only (the loader cannot pass `axis`) | none | ported |
| 30 | registry | iq_ghost (D25) | ii | img | conjugate mirror, per-sample peak | gen: 2 uniforms per call | ported |
| 31 | registry | stimulated_echo (D26) | ii | k | FFT, line factor `1 + a e^{iφ}` | gen: 1 uniform per call | ported |
| 32 | registry | resolution_snr (D28) | ii | k | FFT, Gaussian window, per-sample RMS, complex normals | gen: 2 x N normals per sample | ported |
| 33 | registry | respiratory_motion (D33) | iii | k | line times + breathing trace (`degrade/timing.rs`), AP scale on quantised levels by `warp_slab` (`degrade/slab.rs`, `grid_sample_3d`) gathered per line (`warp::pose_lines_by`), SI line phase (`kspace::ramp`) | gen: 1 float64 uniform per call | ported |
| 34 | registry | local_intermittent_motion (D34) | iii | k | regional bump field, `warp_slab` (border) for the moved block, `warp::pose_lines_by` (`degrade/regional.rs`) | gen: 1 float64 uniform per call, 8 uniforms per sample | ported |
| 35 | registry | metal_artifact (D35) | iv | img | dipole field, GRE `sinc` dephasing, bilinear forward splat in `scatter_add_` order (`degrade/metal.rs`) | gen: 3 + 1 uniforms per sample (second generator `seed + 1`) | ported |
| 36 | registry | chemical_shift_phase (D36) | iv | img | smooth random field (`degrade/smooth.rs`), fat-water gain (`degrade/fat_water.rs`); `fat_map` input | gen: 16 uniforms per sample | ported |
| 37 | registry | flow_ghosts (D37) | iii | k | seeded disc vessel map, FFT, per-line modulation | gen: 11 uniforms per sample | ported |
| 38 | registry | flow_voids (D38) | vii | img | vessel map (`flow.rs::vessels`, shared with flow_ghosts), per-pixel gain through `elementwise::mul_field_threads`, reading `x` and writing `out` in one pass (`Kernel::CoreGather`) | gen: 11 uniforms per sample | ported (bitwise) |
| 39 | registry | inflow_enhancement (D39) | — | — | — | — | refused: no 2-D slice implementation ("a single slice has no entry depth") |
| 40 | registry | b0_drift (D40) | iv | k | line times, readout line shift (`motion::shift_lines`) or EPI PE shift (`degrade/drift.rs`) | none | ported |
| 41 | registry | gradient_delay (D41) | iii | k | PE-only FFT (`kspace::fftc`), odd/even readout ramp | none | ported |
| 42 | registry | gradient_scaling_drift (D42) | vi | k | FFT, per-state FOV scale (`slab::warp_slab`), per-line state gather (`warp::pose_lines_by`) (`gradwarp.rs`) | gen: 3 uniforms per sample | ported |
| 43 | registry | mechanical_vibration (D43) | iii | k | FFT, per-line shift ramp per sample (`kspace::ramp`) | gen: 2 uniforms per sample | ported |
| 44 | registry | correlated_coil_noise (D44) | v | k | FFT, Cholesky (`kernels::linalg::chol`), coil mixing (`kernels::linalg::mix`), complex normals; synthetic covariance only | gen: 2 x N normals per sample | ported |
| 45 | registry | emi_burst (D45) | ii | k | FFT, contiguous line run, complex normals | ctl: 1 uniform per sample; gen: 2 x C n W normals | ported |
| 46 | registry | receiver_gain_drift (D46) | i | k | FFT, per-line gain, `exp2` | ctl: 2 uniforms per sample | ported |
| 47 | registry | adc_clipping (D47) | i | k | FFT, per-sample peak, clamp | none | ported |
| 48 | registry | adc_quantization (D48) | i | k | FFT, per-sample peak, round half-even | none | ported |
| 49 | registry | antialias_rolloff (D49) | ii | img | Butterworth readout gain; optional k-space noise (FFT) | gen: 2 x N normals per sample (with `noise_sigma`) | ported |
| 50 | registry | coil_dropout (D50) | v | k | `coils/dropout.rs` (`d50_*`), per-plane FFT for `partial` | ctl: C + 1 uniforms per sample | ported (multicoil) |
| 51 | registry | b1_transmit (D51) | iv | img | centre-bright + `smooth_field` map on `field_coords` (`degrade/grid.rs`), `object_support`, calibration and signal ratio (`degrade/transmit_signal.rs`); `kappa_map` input | gen: 16 uniforms per sample | ported |
| 52 | registry | dielectric_b1 (D52) | iv | img | standing wave on the mm grid, calibration and signal ratio (`degrade/transmit.rs`) | none | ported |
| 53 | registry | imperfect_fat_sat (D53) | vii | img | two `smooth::smooth_field`s (per-pixel parallel), p99 (`quantile_torch_threads`), `support::object_support_by`, per-sample washout, in-phase add on `try_for_chunks` (`transmit_prep.rs`) | gen + `_fat_seed` gen: 16 + 16 uniforms per sample | ported (1.1e-7) |
| 54 | registry | imperfect_inversion (D54) | vii | img | inversion signal from `qmaps.t1`, `qmaps.pd` at the maps' own extent (`inputs::lifted_map_to`), in-phase add on `try_for_chunks` (`transmit_prep.rs`) | none | ported (5.6e-8; subject input: qmaps) |
| 55 | registry | sar_limited_flip (D55) | vii | img | `kernels::epg` (new: the full EPG FSE train), echo per line from `timing::line_rank`, `kspace::through_kspace` | none (voxel_mm required, unread) | ported (1.2e-6, `SAR_RTOL`) |
| 56 | registry | fov_foldover (D56) | ii | image | per-sample support, PE zero-pad to 3 H, PE-only FFT (`kspace::fftc`), replica filter, FOV window; `axes='pe'` only on a slice | none | ported |
| 57 | registry | tse_t2_blur (D57) | vii | k | FFT, per-line T2 weight (`kspace::through_kspace`, `timing::line_rank`) (`sequence.rs`) | none | ported |
| 58 | registry | t1_shot_blur (D58) | vii | k | FFT, per-line T1-recovery weight (as 57) | none | ported |
| 59 | registry | offres_blur_noncartesian (D59) | iv | img | time-segmented forward on one `kernels::nufft` plan (per segment `image_to_grid` then `interp_at` on the samples the segment's hat weight reaches, the owner's float32 weights), plain forward and ramp-DCF-weighted adjoint, centre gain by the same pair; `masks::traj::{golden_angle_radial, ramp_dcf}` (new: the owner's float64 angle and `RadialDCF`, not `radial`/`radial_dcf`), field by `smooth::smooth_field` (`degrade/offres.rs`); `b0_map_hz`, `trajectory`, `readout_times_s` refused by name | gen: 16 uniforms per sample, drawn before the θ = 0 shortcut | ported (change `out - x` within 2e-3 of the owner's change, `OFFRES_RTOL`; owner against the exact time-segmented operator 7.3e-4, native 3.5e-5, native against owner 7.2e-4) |
| 60 | registry | slice_crosstalk (D60) | — | — | — | — | refused: no 2-D slice implementation ("no neighbouring slice") |
| 61 | registry | through_plane_pve (D61) | — | — | — | — | refused: no 2-D slice implementation ("needs the slice axis D") |
| 62 | registry | spin_history (D62) | — | — | — | — | refused: no 2-D slice implementation ("needs the slice axis") |
| 63 | registry | off_resonance_slice_shift (D63) | — | — | — | — | refused: no 2-D slice implementation ("needs the slice axis") |
| 64 | registry | gfactor_noise (D64) | v | img | `coils::sense::Sense::gfactor` on `coils::alias` sets along PE (`R_slice = 1`: a slice has no slice/kz acceleration), float64 solve by `linalg::inv`, seeded maps `coils::maps_seeded` or the `coil_maps` input, `coil_covariance` input (real, inverted once), `noise::{signal_levels, normal_pair}` (`degrade/sense.rs`); `acceleration` is a list option (`Opt::List`) | gen: `csm` 8 uniforms per coil and sample, `re`/`im` as `per_sample_normal_pair`, drawn before the θ <= 0 shortcut | ported (noise term within 1.8e-6 of the owner given its draws, bound `G_RTOL` 1e-5: the owner solves in complex64; θ <= 0 bitwise; a complex `coil_covariance` refused by name; `voxel_mm` required) |
| 65 | registry | pi_residual_aliasing (D65) | v | img | as 64, `Sense::unfold_difference` (unfoldings with `S (1 + eps)` and `S`), `smooth::smooth_field` per coil (`degrade/sense_pi.rs`); multicoil | gen: `csm` as 64, `eps` 16 uniforms per coil and sample | ported (residual within 8.0e-5 of the owner's residual given its draws, bound `PI_RTOL` 5e-4: a difference of two float32 unfoldings of size eps; θ <= 0 bitwise) |
| 66 | registry | cs_recon_artifacts (D66) | vii | img | `undersample::{band_budget, weighted_outer}` (shared with vd_cartesian), `kernels::haar` (new), `UnitPlan` pair, `noise::signal_levels` | gen: one weighted line draw per call (`lines`) | ported (1.2e-6, `(iterations + 1) FFT_RTOL`) |
| 67 | registry | recon_apodization (D67) | ii | k | FFT, separable hamming/hann/fermi window | none | ported |
| 68 | registry | zero_fill_interp (D68) | ii | k | FFT, central box | none | ported |
| 69 | registry | gradwarp_residual (D69) | vi | img | 16-term cubic displacement, `slab::warp_slab` (border) (`gradwarp.rs`) | gen: 48 normals per sample | ported |
| 70 | registry | field_contrast (D70) | vii | img | ULF stage-1 signal ratio through `kspace::fft2c` both ways, support-mean rescale; a real image stays real | none | ported (per-element bound; subject input: qmaps) |
| 71 | core | gaussian_noise | i | either | std (unbiased) of the magnitude, normals | gen: N (real) or 2 x N (complex) normals, whole tensor | ported |
| 72 | core | rician_noise | i | either | as 71, `sqrt`, `sign` | gen: 2 x N normals, whole tensor | ported |
| 73 | core | gaussian_blur | ii | img | separable Gaussian, torch `reflect` = scipy `mirror` (`kernels::conv::correlate1d_threads`) | none | ported |
| 74 | core | kspace_undersample | ii | k | FFT, 0/1 line mask (`degrade/undersample.rs`) | gen: permutation | ported |
| 75 | core | motion | iii | k | FFT, per-line constant phase | gen: permutation, uniforms | ported |
| 76 | core | bias_field | i | either | linear field, `linspace` | gen: 2 uniforms | ported |
| 77 | core | gamma | i | either | `pow` on the magnitude | gen: 1 uniform | ported |
| 78 | core | contrast | i | either | mean, scale about it | gen: 1 uniform | ported |
| 79-92 | twin | motion, noise, b0, b1, undersampling, gibbs, chemical_shift, eddy_current, spike_noise, rf_zipper, rf_crosstalk, b0_distortion, gradient_nonlinearity, magic_angle | tw | k / img | `degrade/twin.rs`: one chain of the registry kernels in the twin's stage order, then receiver noise at its clean anchor | global, under `rng_scope`; natively one stream per stage | ported (table below) |

Twin stages (`twin_native/<axis>`, characterised 2026-12-05 on `(2, 2, 16, 12)` complex64, CPU,
θ in {0, 0.37, 1}; scratch scripts in the session's cache, not in the repository). Every stage is
`ifft2c(K(fft2c(x)) + n)` with `n` the twin's receiver noise at its clean anchor (σ = 1e-5 of the
per-sample k-space RMS, `digital_twin/receiver_noise.py:12`), which `isolated()` keeps on
(`severity.py:71`), so θ = 0 is never `x` (7.9e-6 to 9.9e-6 of the max). θ maps to the stage's
corruption factor directly (linear schedule). No stage has a parameter, a network or a gradient,
so none stays torch for that reason. "nz": error with the noise normals zeroed, of the max.

| stage | relation to a registry op (loader defaults) | nz error | stage draws | port |
|---|---|---|---|---|
| b0 | `b0` at θ' = 0.3 θ | bitwise | 6 normals per sample | point at `b0` + noise |
| b0_distortion | `b0_geometric_distortion` with `max_b0_strength 0.3, dwell_time 1e-5, sequence "epi"`; different on purpose from the registry default (spin_warp, 5e-5) | 1.2e-7 | 10 normals per sample here | point at the op with those kwargs + noise |
| b1 | none: `bias`'s field and four uniforms with the gain `sin(π/2 clamp(1 + 0.2 θ P, 0.3, 1.7))` | (closed form) bitwise | 4 uniforms per sample | `bias`'s field with the gain as an argument + noise |
| chemical_shift | `chemical_shift`, `max_shift_pixels = 0.01171875 W` | bitwise | none | point at the op + noise |
| eddy_current | `eddy` at θ' = 0.02 θ | bitwise | 2 normals per sample | point at the op + noise |
| gibbs | `gibbs`, `min_truncation_radius 0.85` | bitwise | none | point at the op + noise |
| gradient_nonlinearity | `gradient_nonlinearity`, `max_severity 2e-6` | 1.2e-7 | `randn(2, 10)` per call | point at the op + noise |
| magic_angle | `magic_angle`, `collagen_fraction 0.05` (registry default 0.30, different on purpose) | 1.1e-7 | `rand(B, 194)` per call | point at the op + noise |
| motion | `rigid_motion` with translation 5 θ px and rotation 0.05 θ; the registry hard-codes rotation 0.1 θ (`slice2d/motion.py:171`) | 1.8e-7 | 2 H + min(8, H) uniforms per sample | needs a θ-scaled rotation knob first, then point + noise |
| noise | `complex_gaussian` with `snr_max_db 96.99` and a drawn `snr_min_db = 6.99 + 15 u` per call | bitwise / 1.1e-7 | 1 uniform per call, 2 normal fields per sample | the op's kernel with one extra control draw |
| rf_crosstalk | none: one per-point k-space window `(1 - f) + f exp(-8π²(fx² + fy²))`, f = 0.05 θ | 1.3e-7 | none | `resolution_snr`'s Gaussian window (σ an argument), mixed + noise |
| rf_zipper | `emi`'s tone with one tone at a fixed position (0.25 W px) and `max_amp_ratio 0.15` | 1.2e-7 | H + C uniforms per sample | `emi`'s tone kernel with the position as an argument + noise |
| spike_noise | `spike`, `max_probability 0.01` | bitwise | n + 2 C n uniforms per sample | point at the op + noise |
| undersampling | `cartesian_undersamp`, `R_max 4`, applied after the noise; at θ = 0 the registry returns `x`, the twin does not | bitwise for θ > 0 | `randperm` per call, after the noise draws | point at the op; the draw position is an owner decision |

With the noise on, each pointing stage equals its registry op followed by `complex_gaussian(θ = 0,
snr_max_db = 96.99)` bitwise (b0_distortion, gradient_nonlinearity, magic_angle, motion) or within
2.3e-7 (the k-space ops: one extra FFT pair; a fused kernel is expected bitwise, not run).
The twin binder passes no `voxel_mm`, so motion is 5 px whatever the spacing.

**The port (owner rulings 2026-12-06).** `degrade/twin.rs` maps the twin's kwargs to the ops
above and runs them in `_native_stages`' order; `degrade_into("twin_native", axis, ...,
chain=[...])` runs several stages as one twin with those stages on. One `rigid_motion` kernel
serves the motion stage with its rotation scale. The clean-anchor receiver noise is kept. Draws
are injected as `<stage>.<name>` (the noise: `noise.u`, the SNR uniform, then `noise.re`,
`noise.im`); natively each stage draws from `Stream::new(call seed, "twin_stage", (stage,))`. The
binder's master already keys on run seed, transform, file_id and slice (`twin_seed`); the plane
takes no pass index. `master_seed=None` gives no draw scope: a native draw then raises, and only a
call whose draws are all injected runs. Kwargs are read (`twin::LEVELS`), accepted as unread for a
one-slice, marker-free twin (`motion_amplitude_mm`, `motion_frequency`, `elastic_modes`,
`degradation_schedule_power`, `per_channel_marker_prior`, `coherent_3d_motion`), taken only at
their default (`motion_type`, `motion_composite`, `noise_covariance`, `voxel_spacing_source`,
`voxel_spacing_mm`, `marker_is_water_only`), or refused: `snr_range` (a tuple, which the option
parser does not take) and the source's own keys, as the binder refuses them. `degrade_twin_defaults()` returns every native default under the Python name it mirrors (the kwargs, the `snr_range` ends, the clean anchor and the stage functions' unpassed kwargs); `tests/test_degrade_twin_defaults.py` compares them with the live twin and fails on a twin kwarg or an unpassed stage kwarg the plane does not place.

flow_voids reads `x` and writes `out` in one pass (`mul_field_threads(Some(x))`, which copies a
16 Ki-element piece and runs the same in-place loop, so the NaN signs of a complex product do not
move: 0 differential cases moved). `(4, 8, 256, 256)` complex64, voxel `(2, 1.1, 0.9)`, θ = 0.6,
median of 40 after 2 warm-ups, two runs, ms (before / after / torch owner at the same threads):
1 thread 3.81, 3.93 / 2.89, 2.90 / 4.3 to 4.5; 2 threads 3.71, 3.75 / 2.58, 2.52 / 3.3 to 3.9;
4 threads 3.60, 3.72 / 2.35, 2.40 / 2.7 to 3.7.

**Parity** (`tests/test_degrade_twin.py`, `(2, 2, 16, 12)` complex64, θ in {0, 0.37, 1}, the live
twin's draws injected). Bound per stage: the op's own bound plus one `FFT_RTOL` for the twin's
k-space FFT pair that the chain does not share, i.e. `2 FFT_RTOL`, and `5 FFT_RTOL` for
b0_distortion (EPI: `B0_GEOMETRIC_RTOL = 4 FFT_RTOL`); a chain sums its stages' bounds plus one
`FFT_RTOL` (the nine-stage chain test: `10 FFT_RTOL`). The three stages added on 2026-12-06
derive the same `2 FFT_RTOL`: b1 is an elementwise gain with no FFT of its own (the owner's
float32 expression, `cos`/`sin` libm against SLEEF, a few ulp of a factor at most 1.7) plus the
twin's pair; rf_zipper is `emi`'s tone kernel (its own pair, `FFT_RTOL`) plus the twin's pair;
rf_crosstalk sends the whole image through one window pair where the owner pairs only the blur
term (`FFT_RTOL`, the window's own rounding one ulp of a factor at most 1) plus the twin's pair. Worst error of the output's max: b0 1.95e-7,
b0_distortion 1.70e-7, chemical_shift 2.23e-7, eddy_current 1.52e-7, gibbs 1.67e-7,
gradient_nonlinearity 2.24e-7, magic_angle 1.72e-7, motion 2.89e-7, noise 1.37e-7, spike_noise
1.31e-7, undersampling 1.92e-7, b1 1.54e-7, rf_zipper 1.36e-7, rf_crosstalk 2.27e-7. Native draws: the mask keeps the twin's line count and band on every
seed, and its outer lines are uniform (300 seeds). Throughput, `(8, 4, 256, 256)` complex64, θ =
0.6, median of 20 after 2 warm-ups, one niced process on the i5-1145G7 (ms, native / Python twin):
motion 234 / 556 (1 thread), 81 / 255 (4); b0 56 / 113, 36 / 72; undersampling 50 / 74, 15 / 48;
magic_angle 50 / 96, 31 / 59; b1 29.0 / 75.6, 10.6 / 51.4; rf_zipper 54.8 / 84.9, 18.0 / 58.0;
rf_crosstalk 46.5 / 105.5, 14.8 / 72.0. Peak RSS was not separated: the native calls did not raise the
process high-water mark left by the parity runs (+1 MiB at 1 thread, +4 at 4), the Python twin
raised it by 737 MiB.

**Python defect reproduced, not fixed:** the twin draws its undersampling mask after the
receiver noise from one global stream, so a slice's mask depends on how many slices share the
call. The port draws the mask from permutation sub-stream `N + 1` (`N` the call's noise normals),
which keeps that dependence (`test_degrade_twin.py::test_the_mask_depends_on_the_slice_count_as_the_twin_s_does`).
It should become a per-slice draw in the owner first, then here.

**Reuse for the last three stages (no new kernel):** `b1` is `bias`'s field with the gain as an
argument (`level::bias_gain`; D11 passes `exp(f32(θ max_log_b) cx cy)`, b1 `sin(π/2 clamp(1 +
f32(0.2 θ) cx cy, 0.3, 1.7))`); `rf_zipper` is `emi`'s tone kernel with the positions and
amplitudes as arguments (`interference::readout_tones`; emi draws them, the zipper passes one tone
at `f32((0.75 - 0.5) W)` px, amplitude 1); `rf_crosstalk` is `resolution_snr`'s Gaussian window
with σ as an argument (`windows::gaussian`), mixed as `f32(1 - f) + f32(f) G` and applied by the
k-space window path. Byte differential: 0 existing cases moved.

For the planned rows the primitives and draws columns come from the inventory's static scan and a
grep of the RNG calls per kernel module, not from reading each kernel: check a row before relying on it.

Totals: 87 ported, 0 planned, 5 refused, 0 out of scope.

### Parity of the ported pairs (`tests/test_degrade_signal.py`)

Given the owners' recorded draws (`goldens/gen_degrade_signal_golden.py`, through the loader's
binder), at θ in {0, 0.37, 0.7, 1}, complex and real inputs, plus NaN/inf inputs for the ops no FFT
spreads them through. NaN and inf positions agree in every case. Worst error measured on the
golden, and the bound the test holds:

| op | complex input | real input | bound |
|---|---|---|---|
| complex_gaussian | 1.7e-7 of max | same | 1e-6 of max (FFT; θ = 0 adds noise as the owner does) |
| rician | 3 ulp (phase via `atan2`/`cos`/`sin`) | 1 ulp | 4 / 2 ulp; θ = 0 bitwise `x` |
| bias | 2 ulp | 2 ulp | 2 ulp (torch's `cos`, `exp` are SLEEF) |
| receiver_gain_drift | 1.5e-7 of max | same | 1e-6 of max; θ = 0 bitwise |
| adc_clipping | 1.9e-7 of max | same | 1e-6 of max; θ = 0 bitwise |
| adc_quantization | 2.1e-7 of max | same | 1e-6 of max; θ = 0 bitwise |
| core gaussian_noise | bitwise | bitwise | bitwise |
| core rician_noise | bitwise | 1 ulp (torch's `sqrt` is SLEEF, a midpoint case) | 2 ulp |
| core bias_field | bitwise | bitwise | bitwise |
| core gamma | 3 ulp (torch's scaled complex division, `pow`) | 1 ulp | 4 / 2 ulp |
| core contrast | 7e-8 of max | same | 5e-7 of max (float64 mean against torch's float32 cascade) |

Native draws: each op's output equals its output with the stream's values injected at the
documented layout (`draws.rs`), at every θ tested, so one realisation serves every severity.
Nested in θ, with native draws: `complex_gaussian`'s `(y - x) / sigma(θ)` is one field (and white:
moments within 5/sqrt(N)); `bias`'s `log|y/x| / θ`, `contrast`'s and `bias_field`'s gain per θ
and `gamma`'s `(g - 1) / θ` are constant; `adc_clipping`'s clipped k-space set at a lower θ is a
subset of the higher one's; `receiver_gain_drift` steps the same lines with the same sign at every
θ. Rust unit tests: thread counts 1, 3, 4, 7 bitwise; a sample's result does not depend on the
batch; NaN, ±inf and NaN θ never panic; scalar references for rician and core gaussian.

### Parity of the k-space families (`tests/test_degrade_kspace.py`)

Same protocol on `(2, 4, 8, 6)` (four coils), `goldens/gen_degrade_kspace_golden.py`; a case
carries its axis kwargs (`variant`). Worst error measured on the golden:

| op | complex input | real input | bound |
|---|---|---|---|
| coil_dropout `full` | bitwise | bitwise | bitwise (a select; NaN/inf inputs too) |
| coil_dropout `partial` | 5.9e-8 of max | 3.5e-8 of max | 1e-6 of max (per-plane FFT); θ = 0 bitwise |
| nyquist_ghost | 1.9e-7 of max | 1.6e-7 of max | 1e-6 of max; θ = 0 returns `x` where the owner rounds through the FFT pair |
| partial_fourier | 1.5e-7 of max | 1.5e-7 of max | as nyquist_ghost |
| cartesian_undersamp | 2.1e-7 of max | 1.5e-7 of max | 1e-6 of max given the owner's `randperm`; θ = 0 bitwise |
| spike (θ-scaled and `probability=0.3`) | 1.9e-7 of max | 2.3e-7 of max | 1e-6 of max given the owner's global-RNG draws (recorded by wrapping `rf_interference.per_sample_rand`) |

Native draws: the dead set equals `d50_dead_into` with the call's seed and the sample index, and
is nested in θ, as are the zeroed lines of `partial`; `cartesian_undersamp` keeps the owner's line
count and its kept lines shrink with θ, as do `partial_fourier`'s; `nyquist_ghost`'s odd-line
phase divided by θ is π at every θ; `spike`'s output equals its output with the stream's
uniforms injected at the `n + 2Cn` layout, and its hits at a lower θ are a subset of the higher
θ's, with the same added values. The per-line multiplier (`degrade/kspace.rs`, also D46's
gain) equals a scalar broadcast at 1, 2 and 7 threads; moving D46 onto it left every non-NaN
output bit unchanged (a NaN's sign bit may differ: the row loop vectorises).

Families ii-v (`degrade_{windows,sampling,blur,motion,phase,fields,emi,receive,fold}_golden.npz`,
`(2, 4, 8, 6)` except blur `(1, 2, 16, 14)` and fold `(2, 3, 16, 6)`), worst error over the four
θ, of the output's max, given the owner's draws; bound `FFT_RTOL = 1e-6` unless stated:

| op | complex | real | note |
|---|---|---|---|
| gibbs, t2star_blur, zero_fill_interp, recon_apodization (3 windows) | 2.0e-7 | 2.0e-7 | per-point window |
| resolution_snr, antialias_rolloff (`noise`) | 2.1e-7 | 2.0e-7 | antialias without noise is bitwise |
| vd_cartesian, vd_undersamp, core kspace_undersample | 1.6e-7 | 2.1e-7 | the owner's line draws |
| core gaussian_blur | 3.3e-7 | 4.0e-7 | separable `kernels::conv`, float64 taps |
| translation_drift, sudden/random_motion, core motion, mechanical_vibration | 2.1e-7 | 2.0e-7 | `kspace::ramp` |
| stimulated_echo, eddy, gradient_delay | 1.6e-7 | 2.0e-7 | |
| iq_ghost, concomitant_phase | bitwise | bitwise | no FFT |
| coil_miscal | 4.3e-8 | 4.2e-8 | no FFT; libm `cos` |
| emi, emi_burst, correlated_coil_noise | 1.9e-7 | 1.7e-7 | |
| fov_foldover | 2.2e-7 | 1.9e-7 | PE-only FFT on a `3 H` pad |

Session 4 (`degrade_{warp,radial,flow,fieldmaps}_golden.npz`), same bound: rigid_motion 5.1e-7
(rotation poses; translation-only 2.3e-7), pulsatile_motion 2.9e-7, radial_undersamp 2.3e-7
(the spoke mask itself is bitwise), flow_ghosts 9.2e-8, b0 3.2e-7. The `grid_sample` primitive
(`kernels/interp/grid_sample.rs`, `tests/test_grid_sample.py`) is bitwise against torch 2.13 CPU
built with FMA (its AVX2/AVX-512 path; a torch build without FMA is a tolerance of an ulp or two,
while native's explicit `mul_add` gives the same bits on every CPU) for zeros and border padding. Its 3-D trilinear path
(`grid_sample_3d`, torch's scalar 5-D kernel, no FMA) is bitwise on a volume and on the `D = 1` slab a
slice becomes, same cases. It covers with align_corners true and false, odd and even sizes, taps outside
the image and a NaN coordinate, at 1 and 3 threads: torch fuses `fmadd(g + 1, s, -0.5)` (align
false) and the four-tap sum into an FMA chain, which the primitive reproduces with `mul_add`. The
2-D `nf*` cases add every pair of NaN (both signs), ±inf, 1e30, -0 and finite coordinates on odd
and size-1 axes under both paddings, compared as bits: border clamps a NaN to 0 and ±inf to the
edge (a finite value); zeros returns the NaN of the coordinate's fraction, torch's sign included.
Where native's non-finite behaviour is pinned instead of matching the owner's (for the owner to
rule on once):

| op | input | owner | native (pinned by `tests/test_degrade_kspace.py`) |
|---|---|---|---|
| gibbs, emi, nyquist_ghost, partial_fourier, spike, rigid_motion, b0 | NaN/inf, θ = 0 | rounds through the FFT pair: NaN over the whole plane | returns `x` (`|x|` for a real input) |
| b0 | NaN/inf, θ > 0 | image-space factor between an FFT pair: NaN over the plane | multiplies in image space: only the input's non-finite pixels |
| coil_miscal | NaN/inf | a NaN of torch's sign | a NaN: the sign of NaN on non-finite input is not part of the contract for that op |
| core rician_noise | complex, θ = 0 | `x + 0 σ n`: a `-0.0` part becomes `+0.0` where the draw is positive | the same bits (torch's result; `test_degrade_signal.py::test_core_rician_at_zero_theta_keeps_torchs_signed_zeros`) |
| core gaussian_blur | NaN/inf | depthwise conv turns an inf's neighbours into NaN | the input's non-finite set dilated by the kernel (a subset of the owner's) | Native draws: each new op equals its output with the stream injected at the
documented layout; radial's kept cells grow as θ falls; flow_ghosts' ghost field is linear in θ;
rigid translation satisfies `r(2θ) = r(θ)^2`. Throughput of these five (same protocol as below, one run, ms,
owner / native): rigid_motion 357 / 393 (0.91x, slower) at 1 thread and 153 / 130 (1.2x) at 4;
pulsatile_motion 563 / 236 (2.4x) and 233 / 84 (2.8x); radial_undersamp 26.2 / 33.5 (0.78x,
slower) and 11.2 / 13.1 (0.86x, slower), because the owner `lru_cache`s the spoke cover per
(H, W, seed) and native recomputes it each call; flow_ghosts 30.2 / 18.8 (1.6x) and 19.7 / 11.1
(1.8x); b0 48.7 / 5.3 (9.2x) and 30.1 / 4.6 (6.5x), native skipping the owner's FFT round trip.

Session 5 (`tests/test_degrade_catalogue.py`, `degrade_catalogue_{motion,fieldwarp}_golden.npz`,
`(2, 2, 16, 12)` and `(2, 1, 20, 12)`; `goldens/gen_degrade_catalogue_golden.py`). Float64 owner
draws (`torch.rand(..., dtype=float64)`: D33's `t0`, D34's `block`) are injected as float64
(`degrade_into(draws=...)` takes a float64 array for them; natively variate 0 of the stream's
float64 uniforms). Worst error over the four θ, of the output's max, given the owner's draws:

| op | complex | real | bound | note |
|---|---|---|---|---|
| respiratory_motion (5 variants) | 2.3e-7 | 2.5e-7 | `FFT_RTOL`; θ = 0 bitwise | warp bitwise given the levels |
| local_intermittent_motion (2) | 2.8e-7 | 1.9e-7 | `FFT_RTOL`; θ = 0 bitwise | |
| b0_drift (spin_warp, epi) | 2.4e-7 | 2.3e-7 | `FFT_RTOL`; θ = 0 bitwise | |
| chemical_shift (2) | 3.4e-7 | 2.2e-7 | `FFT_RTOL` (θ = 0 too: the owner's FFT pair runs) | |
| b0_geometric_distortion (3) | 1.7e-6 (epi) | 2.1e-6 (epi) | **exception**: `B0_GEOMETRIC_RTOL = 4 FFT_RTOL` | spin_warp < 1e-6; the field's float32 mean (torch's cascade, float64 here) moves an EPI pixel 8x further |
| susceptibility (2) | 1.4e-6 | 5.7e-7 | **exception**: `SUSCEPTIBILITY_RTOL_PER_PHASE (1 + 2π θ)` | the field's FFT-pair error enters as the phase |

The **exceptions** to the 1e-6 bound (two here, `GEOMETRIC_WARP_RTOL` in session 7) are named constants in the test and wait on the owner:
torch's float32 mean follows its CPU-dispatched summation order, which native does not chase.
Options the owner's `**kw` delegates swallow (`slice2d/fields.py:187` b0, `:198` b0_geometric,
`:221` chemical_shift, `:264` magic_angle) raise here: native has no silent fallback.
`n_states` must be a Python `int`, as the owner's `isinstance` check (`Opt::Int`).
NaN and inf positions agree with the owner on every recorded non-finite case (no new pinned rows).
`kernels/interp/bicubic.rs` (`F.interpolate(mode="bicubic")`, `tests/test_bicubic.py`) is bitwise
against torch 2.13 CPU on up-, down- and same-size, odd sizes, one-pixel axes, NaN/inf, both
align_corners, 1 and 3 threads, with torch dispatched to AVX-512 or AVX2 (both checked through
`ATEN_CPU_CAPABILITY`): the FMA contractions of those kernels (source index, two of the three
Horner steps of each polynomial, three of the four products of each tap sum) were identified on
delta inputs and are reproduced with `mul_add`. torch's `DEFAULT` (no-SIMD) kernel does not fuse
and differs by an ulp or two (15 596 of the golden's values). `kernels/interp/bilinear.rs` (`F.interpolate(mode="bilinear" | "nearest")`, one channel, `tests/test_bilinear.py`) follows torch 2.13.0's source (`cf30153`, `UpSampleKernel.cpp`): `upsample_bilinear2d_kernel_impl_float` runs `upsample_linear_channels_last` when `Ho + Wo <= 128` (four products `v w_y w_x` summed in order) and `InterpolateNonSeparable` otherwise (rows outside); the order was confirmed at 100% against torch's unfused `DEFAULT` build, and the AVX2/AVX-512 contraction (source index, `fma(a, wa, b wb)` then `fma(v, w, acc)`) found by testing every placement; the earlier two-tap guess failed because every probed size was on the `<= 128` kernel. Bitwise live against torch (skipped on a `DEFAULT` CPU), float32 and float64, both align_corners, NaN/inf; nearest's two index rules (`nearest_idx` with its identity and 2x shortcuts, and `floorf(i * scale)` with a double scale for float64) likewise. Native draws equal the stream at each module's documented layout;
D34's moved lines are one block that grows with θ, D33's shift-only line phase satisfies
`r(2θ) = r(θ)^2`, and susceptibility's phase is linear in θ.

Session 6 (`degrade_catalogue_{inputs,field}_golden.npz`, `(2, 3, 16, 12)` and `(2, 2, 16, 12)`,
plus the motion golden's `vox` variants; the input arrays are recorded as `input__` keys). Worst
error over the four θ, of the output's max, given the owner's draws and inputs, all under
`FFT_RTOL`: respiratory_motion with `voxel_mm` (pe and ro SI axes) 2.7e-7, local_intermittent_motion
with `voxel_mm` 2.3e-7, flow_ghosts with a `vessel_map` per sample or per coil 9.4e-8 (clamped
from outside [0, 1]), correlated_coil_noise with a complex `coil_covariance` in non-unit scale
2.0e-7, chemical_shift with a `fat_fraction_map` 2.8e-7, chemical_shift_phase 1.0e-7 (with a
`fat_map`, real: bitwise), magic_angle 6.8e-7 (`tissue_class="brain"` bitwise). Native draws
equal the stream at the documented layouts; chemical_shift_phase's gain falls and magic_angle's
rises monotonically in θ. NaN and inf positions agree on every non-finite case.

Session 7 (`degrade_catalogue_{transmit,geometry}_golden.npz`, `(2, 2, 12, 10)` and `(2, 2, 14,
11)`; voxel sizes per variant recorded as `voxel__` keys, `kappa_map` as `input__`). Worst error
over the four θ, of the output's max, given the owner's draws; θ = 0 bitwise for all four (the
owners return `x`): b1_transmit 3.6e-7 (default, GRE, Ernst with TR, TSE, voxel grid, `kappa_map`
per sample and per coil), dielectric_b1 2.8e-7 (unit voxel, 7 T with mm voxels, GRE), metal_artifact
2.5e-7 (spin and gradient echo, mm voxels, a strong field; the splat is in `scatter_add_` order),
all under `FFT_RTOL`; geometric_warp 1.07e-6, a third **exception**: `GEOMETRIC_WARP_RTOL = 2
FFT_RTOL`, because the displacement field differs by ulps from two sources, torch's dispatched order for
the mode sum's tail and SLEEF `sin`/`cos` against libm, and the field moves pixels by up to 16 px. NaN and inf positions agree on every non-finite case (metal's
out-of-FOV sources add `NaN 0` to the clamped edge pixel, as the owner's). Native draws equal the
stream at the documented layouts (metal: stride 4, `rand` at 0, `z0` at 3). Properties: the
spin-echo gain of b1_transmit and dielectric_b1 is at most 1 and non-increasing in θ inside the
support and exactly 1 outside; metal's void is nested in θ; geometric_warp's displacement of a ramp
is at most `θ max_amplitude_px` and grows with θ. Owner semantics kept on purpose: b1_transmit's
`voxel_mm=None` is the per-FOV unit grid, not the 1 mm voxel (they differ on a non-square plane).
Native differences: `t1_ms` is a number only (a T1 map raises), and `kappa_map` keeps the input's
dtype where a float64 map promotes the owner's output to float64.

Session 8 (`degrade_catalogue_{sequence,flow2,warp2,prep,fatsat}_golden.npz`, `(2, 2, 13, 10)`
to `(2, 3, 16, 12)`, `goldens/gen_degrade_catalogue2_golden.py`; `qmaps` given as `input__…__qmaps.t1`).
Worst error over the four θ and every variant, of the output's max, given the owner's draws, all
under `FFT_RTOL` (no new exception), θ = 0 bitwise where the owner returns `x`: slice_pve 4.1e-7,
tse_t2_blur 3.0e-7, t1_shot_blur 2.9e-7, gradient_scaling_drift 2.4e-7 (FFT pair), imperfect_fat_sat
1.1e-7, imperfect_inversion 5.6e-8 (libm `exp`/`atan2` against SLEEF), gradient_nonlinearity 7.7e-7
(the displacement's sum order; the sampling is bitwise); flow_voids and gradwarp_residual bitwise on
every case (40 and 24). Draws: gradient_nonlinearity 20 normals per call (the twin primitive's global
`torch.randn(2, 10)`), gradwarp_residual 48 normals per sample, gradient_scaling_drift 3 uniforms per
sample, flow_voids 11 uniforms per sample, imperfect_fat_sat 16 + 16 uniforms per sample (stride 32:
`rand` at 0, `fat` at 16, the owner's two generators); the rest draw nothing. Refused as the owner
refuses (`tests/test_degrade_catalogue2.py`): tse `etl` below 2 or not an int, a non-positive or
non-numeric time, an unknown `order`; t1 `fa_deg` outside (0, 90) and the owner's `math domain error`;
gradwarp `eps_max < 0`; drift `n_states < 1`, `static_fraction` outside [0, 1], more states than
lines; fat-sat `band_hz <= 0`, `fat_fraction` outside [0, 1]; inversion without `qmaps` or `ti_ms`.
Native differences: `max_train_over_t2 = 0` raises `ValueError` where the owner raises
`ZeroDivisionError`; `max_order` and `sh_coefficients` on gradient_nonlinearity raise `TypeError`
where the owner's `_delegate_gradient_nl` swallows them in `**kw`. Digests: sha256 of each op's
native output at θ = 0.6, equal at 1 and 4 threads; they pin this CPU's libm, FFT and dispatch, so a
different CPU family may need them re-read (not widened).

Session 9 (`degrade_catalogue_{sar,field2,cs}_golden.npz`, `(2, 2, 15, 10)` and `(2, 2, 14, 11)`,
`goldens/gen_degrade_catalogue3_golden.py`; kernels `goldens/gen_{epg,haar}_golden.py`). The EPG
kernel against `epg.simulate_full_epg_fse` on 225 trains (2510 echoes): 1554 echoes bitwise, every
echo within the first-order bound `((3n + 1) 2^-22 + (8n + 2) 2^-24) Σ|path|` (echo `n`: at most
`3n + 1` transcendental factors, each within an ulp in libm and in SLEEF, and `8n + 2` roundings;
`Σ|path|` is the recursion on the coefficients' magnitudes), worst 0.106 of it. Haar: 14 planes,
real and complex, forward and inverse, bitwise. Ops, worst error of the output's max over every
variant and θ: sar_limited_flip 1.2e-6 under `SAR_RTOL = 2 FFT_RTOL` (new, owner decision pending:
the echo weights carry the EPG difference into a whole line's spectrum); cs_recon_artifacts 1.2e-6
under `(iterations + 1) FFT_RTOL` (derived: the data-consistency projection and the soft threshold
are non-expansive, so each iteration adds at most one FFT pair's error); field_contrast within a
per-element bound `FFT_RTOL (κ_s,i + κ_t,i) |y_i| + FFT_RTOL max |y|`, `κ_i = max S / S_i` over the
plane (each signal carries the FFT pair's error of its plane's peak, so the ratio's relative error
grows where the signal is small; worst 4.0e-6 of the max on the GRE variant). θ = 0 bitwise for all
three. Draws: sar and field none, cs one weighted line draw per call (the owner's `multinomial` over
the ACS complement, recorded as line indices). Refused as the owner (`tests/test_degrade_catalogue3.py`):
sar `etl`, the times, an echo outside the train, NaN `te_ms`; field `b0_T`/`floor_field_T`/`beta`/
`gamma_t2` not a finite positive number (a bool included), `ti_ms`, `te >= tr`, an unknown sequence,
`fa_deg`; cs `r_max`, `lambda_max`, `lambda_ramp`, `center_fraction`, `iterations`, `alpha`. Native
differences: sar raises `ValueError` for an infinite `te_ms` where the owner raises `OverflowError`;
cs refuses `wavelet_levels` outside [0, 16], which the owner does not check. A Python `bool` is now
its own option kind (`Opt::Bool`): an int everywhere except where the owner refuses one
(`check_positive` in tse/t1, `flow_vessels.check_positive`, the TSE `etl`, field_contrast's `_positive`).

At a larger plane (`degrade_large_golden.npz`, `(1, 2, 40, 33)`, odd W): resolution_snr 2.7e-7,
vd_undersamp 2.8e-7, emi 2.9e-7. Non-finite inputs: NaN and inf positions agree with the owner
for every op whose non-finite case is recorded, except where the owner's arithmetic spreads them
and native's does not, which the test pins instead: `gibbs` and `emi` at θ = 0 return `x` where
the owner smears a NaN over the plane through the FFT pair, and `gaussian_blur`'s non-finite set
is the input's dilated by the kernel (through the reflect pad), a subset of torch's (its conv turns
an inf's neighbours into NaN). Complex additions follow torch's `a + alpha b` form
(`elementwise::add_alpha`), so an infinite part makes its partner NaN as in torch.

Native draws (`tests/test_degrade_native_draws.py`): each op's output equals its output with the
stream's values injected at the documented layout; the readout phase of the motion ops satisfies
`r(2θ) = r(θ)^2`; `coil_miscal`'s and `emi`'s deviations are linear in θ; vd_cartesian's and core
kspace_undersample's kept lines shrink with θ; core motion's moved lines and `emi_burst`'s burst
lines at a lower θ are a subset of the higher θ's, with the same values.

### Throughput (`degrade_into` vs the owner through its binder)

Input `(1, 16, 320, 320)` complex64: one slice with 16 coils (`rician` on its magnitude), θ = 0.6,
native draws. Median of 20 calls after 3 warm-ups, ms, two runs (ranges span both). i5-1145G7,
one niced process, torch threads = native threads. Owner = `SOURCES[source].bind(axis).run`.

| pair | threads | owner | native | native / owner speed |
|---|---|---|---|---|
| complex_gaussian | 1 | 51.4-52.6 | 19.8 | 2.6x |
| | 4 | 36.1-36.4 | 6.4-6.5 | 5.6x |
| rician | 1 | 134.8-135.4 | 18.4 | 7.3x |
| | 4 | 134.9-135.3 | 6.0-6.2 | 22x |
| bias | 1 | 2.32-2.34 | 2.17-2.20 | 1.07x |
| | 4 | 1.73-1.87 | 2.22-2.24 | **0.77-0.85x (slower)** |
| adc_quantization | 1 | 35.6-36.8 | 16.0 (19.0 before the peak moved to `min_max_by_threads`) | 2.2x |
| | 4 | 22.2-24.6 | 6.5-6.6 (12.1-12.2 before) | 3.4-3.7x |
| core gaussian_noise | 1 | 23.3-23.4 | 21.0-21.1 | 1.1x |
| | 4 | 22.8-23.1 | 9.8-9.9 | 2.3x |

The k-space families, same protocol (θ = 0.6, `coil_dropout` in `partial` mode):

| pair | threads | owner | native | native / owner speed |
|---|---|---|---|---|
| coil_dropout (partial) | 1 | 34.6-34.7 | 4.16-4.23 | 8.2-8.3x |
| | 4 | 20.0-20.2 | 4.10-4.17 | 4.8-4.9x |
| nyquist_ghost | 1 | 25.5-25.6 | 13.3-13.4 | 1.9x |
| | 4 | 15.5-16.8 | 5.89-5.90 | 2.6-2.9x |
| partial_fourier | 1 | 31.0-31.1 | 13.4-13.8 | 2.2-2.3x |
| | 4 | 18.0-20.0 | 5.86-5.89 | 3.1-3.4x |
| cartesian_undersamp | 1 | 25.7 | 13.3-13.8 | 1.9x |
| | 4 | 15.6-15.7 | 5.91-5.94 | 2.6-2.7x |
| spike | 1 | 109.0-109.1 | 19.6-19.9 | 5.5-5.6x |
| | 4 | 59.5-60.5 | 10.5-13.8 | 4.4-5.6x |

Families ii-v, same protocol, one run each:

| pair | t=1 owner | t=1 native | speed | t=4 owner | t=4 native | speed |
|---|---|---|---|---|---|---|
| gibbs | 32.2 | 17.8 | 1.8x | 17.2 | 16.4 | 1.04x |
| recon_apodization | 32.8 | 17.8 | 1.9x | 21.9 | 8.7 | 2.5x |
| resolution_snr | 59.6 | 38.4 | 1.6x | 47.8 | 22.4 | 2.1x |
| vd_cartesian | 29.9 | 15.5 | 1.9x | 21.5 | 9.9 | 2.2x |
| core gaussian_blur | 76.0 | 20.2 | 3.8x | 60.3 | 12.4 | 4.9x |
| core kspace_undersample | 36.7 | 16.4 | 2.2x | 20.6 | 7.6 | 2.7x |
| translation_drift | 39.9 | 17.1 | 2.3x | 22.2 | 8.5 | 2.6x |
| random_motion | 21.6 | 16.8 | 1.3x | 23.5 | 8.6 | 2.7x |
| mechanical_vibration | 35.0 | 16.8 | 2.1x | 22.8 | 8.1 | 2.8x |
| eddy | 30.2 | 15.9 | 1.9x | 20.3 | 7.6 | 2.7x |
| iq_ghost | 35.5 | 13.1 | 2.7x | 22.5 | 12.7 | 1.8x |
| coil_miscal | 3.5 | 4.5 | **0.78x (slower)** | 2.7 | 4.2 | **0.64x (slower)** |
| core motion | 39.5 | 16.4 | 2.4x | 25.1 | 7.5 | 3.3x |
| emi | 48.8 | 25.6 | 1.9x | 29.8 | 15.4 | 1.9x |
| emi_burst | 49.8 | 21.9 | 2.3x | 31.9 | 11.3 | 2.8x |
| correlated_coil_noise | 77.3 | 46.8 | 1.7x | 52.6 | 19.7 | 2.7x |
| fov_foldover | 132.2 | 59.6 | 2.2x | 71.7 | 40.5 | 1.8x |
| stimulated_echo | 40.5 | 16.1 | 2.5x | 25.3 | 7.9 | 3.2x |
| gradient_delay | 40.7 | 13.6 | 3.0x | 26.5 | 7.4 | 3.6x |

Not scaling on four threads, cause not profiled: `gibbs`; `iq_ghost` (its mirror-add loop is
serial) and `emi` (its tone sum per row is serial) are the likely costs there. Slower: `coil_miscal` builds its map with four libm `cos` per pixel
serially, where the owner's are vectorised SLEEF. Not measured: other CPUs, the cluster.

Session 5 (families iii and iv), same protocol, one run (2026-12-05):

| pair | t=1 owner | t=1 native | speed | t=4 owner | t=4 native | speed |
|---|---|---|---|---|---|---|
| respiratory_motion | 274.4 | 466.7 | **0.59x (slower)** | 228.1 | 158.7 | 1.4x |
| local_intermittent_motion | 66.9 | 78.9 | **0.85x (slower)** | 53.0 | 30.7 | 1.7x |
| b0_geometric_distortion | 14.9 | 45.2 | **0.33x (slower)** | 14.5 | 19.7 | **0.74x (slower)** |
| chemical_shift | 30.0 | 14.4 | 2.1x | 19.7 | 6.4 | 3.1x |
| susceptibility | 9.5 | 9.4 | 1.0x | 5.1 | 9.0 | **0.56x (slower)** |
| b0_drift | 31.0 | 14.4 | 2.2x | 17.7 | 6.4 | 2.8x |

Session 6 (2026-12-05, i5-1145G7, `degrade_ops.py`, 3 warm-ups, median of 9, two interleaved
before/after runs): `grid_sample` makes each point's taps once and reads them for every channel and
both parts of a complex sample (before: once per channel and part, 32 times for 16 coils),
row-parallel, writing the output directly (no part planes, no zero-filled k-space, grids built
when a pose is rendered). Both builds dispatch the loops to AVX-512 or AVX2+FMA. Native ms, before → after,
the two runs, and the owner's range over the four runs:

| cell | t=1 before | t=1 after | owner t=1 | t=4 before | t=4 after | owner t=4 |
|---|---|---|---|---|---|---|
| rigid_motion | 419 / 456 | 137 / 130 | 407-419 | 154 / 166 | 59 / 55 | 166-222 |
| b0_geometric_distortion | 50 / 52 | 8.3 / 8.4 | 16.6-17.8 | 19.6 / 27.5 | 4.1 / 3.6 | 17.0-19.0 |
| respiratory_motion | 494 / 544 | 126 / 127 | 255-350 | 172 / 175 | 53 / 56 | 234-264 |
| local_intermittent_motion | 89 / 110 | 36 / 36 | 61-79 | 36 / 41 | 22 / 17 | 53-66 |
| respiratory_motion, 16 x 1 | 483 / 515 | 376 / 385 | | 506 / 520 | 372 / 511 | |

The `16 x 1` layout rebuilds a level's grid per sample (one alive at a time); it is still faster.

Before session 6, cause not profiled: the three warps ran native `grid_sample` (scalar, bitwise with torch's
FMA order) on the real and imaginary parts as two passes, with one `warp_slab` per used breathing
level for `respiratory_motion`, where torch's vectorised kernel samples the `2C` channels at once;
`susceptibility` upsamples and transforms one plane per sample and builds its factors serially, so
four threads do not help.

`coil_dropout` transforms only the dead coils' planes (5 of 16 here), where the owner transforms
all 16; its planes run one after another, so four threads do not help (one plane is too small to
split well). `spike` reads `u1`, `u2` only at hit positions, where the owner draws and transforms
all `2 C H W`; its hit loop is serial. The line ops are FFT-bound: two transforms and one pass.

Re-measured after the degrade loops moved onto `elementwise::try_for_chunks` (16 Ki chunks, was
8 Ki) and the receive peak onto `select::min_max_by_threads`: `adc_quantization` gained from the
parallel peak; the other four pairs are within the run-to-run spread of the table (one run of
core `gaussian_noise` on four threads read 13.1 ms, the repeat 9.6 ms).

`complex_gaussian` needs no FFT with native draws (unitary noise, see `noise.rs`); `rician`'s
owner pays `torch.quantile(dim=1)`, a full sort. Where native is slower: `bias` on four threads.
The op is 102,400 `exp` plus one complex multiply per element; the owner's SLEEF `exp` and AVX
complex multiply beat libm `exp` here, and the native field (one sample) and multiply (16 planes)
each start their own threads. A first version that indexed the field modulo the plane size per
element was 0.65x on one thread; the plane-wise multiply brought it level. Not measured: other
CPUs, the cluster, the batch layout `(16, 1, 320, 320)`.

Session 8 (2026-12-05, i5-1145G7, `degrade_ops.py --reps 9`, 3 warm-ups, one run, median ms,
owner / native, `(1, 16, 320, 320)` complex64, θ = 0.6; release wheel):

| op | t=1 | t=4 |
|---|---|---|
| slice_pve | 30.4 / 14.3 (2.1x) | 19.8 / 7.1 (2.8x) |
| tse_t2_blur | 32.5 / 13.8 (2.4x) | 22.7 / 7.5 (3.0x) |
| t1_shot_blur | 33.3 / 14.7 (2.3x) | 20.8 / 6.2 (3.4x) |
| flow_voids | 3.5 / 5.5 (0.64x, slower) | 2.3 / 5.7 (0.41x, slower) |
| gradient_nonlinearity | 20.6 / 10.0 (2.1x) | 18.7 / 4.1 (4.6x) |
| gradwarp_residual | 34.2 / 13.3 (2.6x) | 32.8 / 8.3 (3.9x) |
| gradient_scaling_drift | 410 / 143 (2.9x) | 359 / 62 (5.8x) |
| imperfect_inversion | 28.8 / 54.7 (0.53x, slower) | 14.7 / 53.8 (0.27x, slower) |
| imperfect_fat_sat | 184 / 72 (2.6x) | 76 / 73 (1.05x) |

Where native is slower or does not scale, from reading the code (not profiled): imperfect_inversion
runs `atan2`, `sin_cos` and `exp` per element serially through libm, where torch runs SLEEF vectorised
on its threads; imperfect_fat_sat's phasor add is the same serial loop and dominates at four threads;
flow_voids builds its vessel discs and multiplies serially per sample (the owner's are vectorised
tensor ops). Parallelising the phasor loop (`elementwise::try_for_chunks`) is the next step for both
prep ops; replacing `polar(1, angle(x))` by `x / |x|` would be faster still but leaves the owner's
non-finite semantics.

Session 9 (2026-12-06, same CPU and protocol, release wheels; "before" is 49f18a1997, median ms,
owner / native). Profiled first (gate build, timing each part): at one thread the in-phase add was
45 of 61 ms (inversion) and of 84 ms (fat-sat), 28 ms of it libm `atan2` and `sin_cos`; inversion
also ran `exp` once per coil (16x) and cloned its f64 maps; fat-sat ran its smooth fields serially;
flow_voids indexed `k % per` per element. Now: the add and the smooth fields run on
`try_for_chunks` (fixed 16 Ki chunks, so the bytes do not depend on the thread count), inversion's
Δ is computed at the maps' own extent and indexed per plane, fat-sat's washout is per sample, and
flow_voids builds a per-pixel gain and multiplies plane-wise (`mul_field_threads`).

| op | before t=1 | after t=1 | before t=4 | after t=4 |
|---|---|---|---|---|
| flow_voids | 3.97 / 4.71 | 3.11 / 2.61 (1.2x) | 2.03 / 5.00 | 1.89 / 3.16 (0.60x, slower) |
| imperfect_inversion | 24.4 / 49.1 | 24.3 / 42.2 (0.58x, slower) | 13.8 / 49.9 | 13.8 / 13.2 (1.05x) |
| imperfect_fat_sat | 160 / 69.6 | 168 / 57.2 (2.9x) | 63.5 / 68.4 | 65.4 / 21.7 (3.0x) |
| sar_limited_flip | | 31.4 / 13.6 (2.3x) | | 20.4 / 4.7 (4.3x) |
| field_contrast | | 26.7 / 26.3 (1.0x) | | 18.8 / 24.7 (0.76x, slower) |
| cs_recon_artifacts (`--reps 3`) | | 2055 / 715 (2.9x) | | 1593 / 209 (7.6x) |

Still slower: inversion at one thread is bound by libm `atan2` + `sin_cos` (about 28 ms, the floor
of the owner-equivalent arithmetic; SLEEF is vectorised); flow_voids at four threads is a 4 MiB
multiply where the thread start costs about what it saves; field_contrast runs its two signal FFT
pairs on one map plane and its support sums serially (not parallelised yet).

## Collate strategies (`collate/`, `py/collate*.rs`, not wired)

`src/spectramr/data/plane/collation/` gives each strategy of `data/collation/strategies.py` the
owner's signature, plus `threads=` and `out=` (caller-owned tensors, shapes from `layout(batch)`).
Rust plans each key (stack, centre-pad, squeeze, depth fold, slab fold, sequence pad or truncate,
physics end-pad, graph concatenation) and moves the bytes with the one stack, gather and permute
kernels, GIL released. Python keeps the walk over item containers: torch's own `default_collate`
walk with the tensor leaf on `plane_stack`, and the PyG `Batch` object around the flat arrays from
`graph_cat` and `graph_batch_vector` (owner ruling). Parity is bitwise against the owner
(`tests/unit/data/plane/collation/`): same keys in the same order, dtypes, shapes, bytes, lists,
pad records, error classes and messages.

| Inventory row (`data/collation/`) | Rust / plane entry | Parity |
|---|---|---|
| `CollateStrategy` (ABC) | not ported: an interface, no behaviour | — |
| `ImageCollateStrategy` | `collate::image`, `collate_image("image", ...)` | bitwise; f32, f64, c64, f16, ragged, squeeze, flatten, variable shapes, NaN/inf refusal |
| `SlabCollateStrategy` | `collate::slab`, `collate_image("slab", ...)` | bitwise; `middle` target is contiguous (owner: strided view) |
| `GraphCollateStrategy` | `collate::graph`, `graph_cat`, `graph_batch_vector` | bitwise on attributes, `batch`, `ptr`, `_slice_dict`, `_inc_dict`, `follow_batch`, `to_data_list`; homogeneous `Data`, tensor attributes only |
| `SequenceCollateStrategy` | `collate::sequence`, `collate_sequence` | bitwise; zeros and repeat, truncation, f32, i64, c64 |
| `MixedModalityCollateStrategy` | Python composition over plane strategies | bitwise |
| `RobustCollateStrategy` | torch walk, `plane_stack` leaf | bitwise |
| `FlowCollateStrategy` | key check, torch walk, `plane_stack` leaf | bitwise |
| `PhysicsCollateStrategy` | `collate::physics`, `collate_physics_column` | bitwise; dict, tuple, tensor, 1-D, 2-D, N-D |
| `CollateStrategyFactory` | `factory.create`, name check `collate_strategy` | same names, same message |
| `CollationStrategySelector` | not ported: config-to-kwargs mapping, no data work | — |
| `remove_padding` / `split_padded_batch(es)` | not ported: slicing returns views, nothing to move | — |
| `hold_as_pair` / `rebuild_from_pair` / `lift_on_device` | `hold_as_pair_into`, `rebuild_from_pair_into` (earlier); `lift_on_device` not ported: a device copy | bitwise (pair rebuilt after a plane collate) |
| `check_batch_precision` / `PrecisionGuardedCollate` / `guard_collate` | `collate::guard`, `collate_check_precision` | same pass or raise, same message, for single, double, double/f32 compute, half, header |

Differences from the owner, all refusals rather than other values: items of mixed dtypes raise
(`torch.stack` promotes); unknown options raise at construction (the owner raises at the first
batch or never); items must be CPU tensors without grad; `padding_mode` reflect, replicate and
circular raise `NotImplementedError` with torch's text, as the owner's `F.pad` call does.

Peak memory: the batch, plus the per-key pad maps (one `isize` per output index per axis).

### Throughput (the three most used strategies vs the owner)

Strategy census over `experiments/` (2026-12-05, through `CollationStrategySelector.AUTO_SELECT_MAP`):
image serves nearly every arm (472 name it explicitly, and every image-family `dataset_type`
selects it), robust 8 (`m4raw_triplet`), slab 1 (`enable_slab_mode`), flow 1 (`flow_synthetic`);
graph, sequence, physics and mixed 0. Measured: image, robust, slab.

`native/profile/collate_strategies.py`: 8 items of `(16, 320, 320)` complex64 (105 MB per
batch), `image_ragged` with every other item 312 columns wide; median of 20 after 3 warm-ups, each
side in a fresh child; peak is `VmHWM` above a child that only built the items. Two runs on an
i5-1145G7 (4 cores, AVX-512), milliseconds, run 1 / run 2 (`slab_d5`: two later runs):

| Case | Threads | Owner ms | Plane ms | Owner peak MiB | Plane peak MiB |
|---|---|---|---|---|---|
| image (stack) | 1 | 41.1 / 40.3 | 43.6 / 38.9 | 217 / 224 | 235 / 235 |
| image (stack) | 4 | 19.1 / 15.0 | 17.9 / 14.8 | 218 / 218 | 235 / 236 |
| image (ragged, pad) | 1 | 67.0 / 54.5 | 44.1 / 37.4 | 348 / 336 | 238 / 238 |
| image (ragged, pad) | 4 | 35.4 / 32.1 | 30.2 / 27.6 | 310 / 298 | 238 / 238 |
| robust | 1 | 36.0 / 33.2 | 36.0 / 45.8 | 233 / 214 | 238 / 229 |
| robust | 4 | 14.8 / 19.6 | 13.3 / 16.7 | 220 / 214 | 236 / 236 |
| slab | 1 | 42.0 / 53.1 | 43.3 / 46.3 | 236 / 236 | 251 / 251 |
| slab, depth 1 | 1 | 42.0 / 53.1 | 43.3 / 46.3 | 236 / 236 | 251 / 251 |
| slab, depth 1 | 4 | 18.1 / 19.4 | 18.7 / 20.3 | 223 / 223 | 239 / 239 |
| slab, `(4, 320, 320, 5)` | 1 | 113.6 / 111.3 | 52.9 / 53.2 | 383 / 383 | 273 / 273 |
| slab, `(4, 320, 320, 5)` | 4 | 61.9 / 56.9 | 23.4 / 24.2 | 368 / 368 | 257 / 258 |

Equal shapes are level: both sides make one copy into a freshly allocated batch, and the page
faults of that allocation dominate (the same collate into a caller-owned `out` buffer is 6.6 ms
on one thread). Where the owner pads (`F.pad` per item, then `torch.stack`), the plane writes each
item once into its padded slot: 1.3x to 1.5x faster on one thread, about 1.15x on four, and 60 to
110 MiB less peak. A slab with depth (the fold transposes) is 2.1x faster on one thread, 2.4x on
four, with 110 MiB less peak. On equal shapes the plane's peak is 11 to 18 MiB higher (the
extension and its pad maps). Robust on one thread was 1.4x slower in one run of four and level in
the other three (35.8 vs 34.7 and 35.6 vs 35.9 ms in two later runs). Before the fast non-finite
scan (an OR over exponent bits, the counterpart of the owner's `sum()` test) the plane image
collate was 2.1x slower; before the permute kernel merged source-adjacent axes, the depth-1 slab
(the only slab arm, `patch_size: [256, 256, 1]`) was 1.4x slower. Not measured: other CPUs, the
cluster, graph, sequence and physics.

## Dataset classes (`datasets/`, `py/datasets.rs`, `plane/datasets/`, not wired)

A dataset core is a `DatasetIndex`: entries in item order (file, leading-axis slice or whole
array, group, linked files by role, values derived from the file at build, values stamped per
item), built once from the records of one split. The split stays with its Python owner, which
passes the selected records in; nothing here re-splits or re-orders. The index has one canonical
byte form (`datasets/codec.rs`), so `digest()` (blake2b-256, hex) names it for provenance and
`pickle` ships it to a worker as bytes. `get(i)` reads through the `core` readers with the entry's
selection, GIL released, and returns a `sample::Subject` plus the owner's aliases and key order;
the thin Python class of the owner's name wraps it in plane images (`plane/datasets/`).

Each owner is one `Family` (`datasets/family.rs`): `parse` reads its options through
`datasets/options.rs` (every option required, an unread name raises), `derive` fills build-time
values (fastMRI: voxel spacing through `index::derive_each`; M4Raw: nothing, its record pass is the
owner's), `item(i, entry)` serves item `i`. A registry maps the family name to its constructor;
`DatasetIndex` holds one boxed family. Shared steps (`datasets/steps.rs`): the read of an entry's
selection only, the linked files of a role under a declared missing-file policy (`Raise`, or
`Note` as M4Raw's repetitions), and the stamps in the owner's order; the held dtype (`held.rs`)
and the coil modes (`coil.rs`) are steps too. A new dataset adds one `Family` and one registry row.

Families (rows share index and item logic): **A** fastMRI-style k-space HDF5; **B** M4Raw
(repetitions, triplets, pair draws, stores); **C** paired low/high field and cross-field; **D**
NIfTI/ITK volumes (field maps, quantitative, cine, bSSFP, fMRI); **E** DICOM series; **F** synthetic
generators; **G** other k-space formats (BART, ISMRMRD); **H** index, split, staging, routes;
**I** wrappers and derived outputs. Inventory section 9, checked against the code 2026-12-05
(line numbers corrected; FlowSynthetic, Burgers/Darcy and the repetition triplet are reached).

| # | dataset | file | fam | formats | item contract | pairing | status |
|---|---|---|---|---|---|---|---|
| 1 | BartKspaceDataset | bart_dataset.py:120 | G | `.cfl`/`.hdr` | file: `input`/`target` recon (C,H,W,1), `kspace` re/im (2L,H,W,1), opt. `b0_map`/`b1_map` | target = input (copy) | **ported** for `sampling: cartesian` (`datasets/bart.rs`, family `bart_kspace`, on `core::cfl`): the owner's canonical permute and its two refusals and re/im k-space in the family; the RSS recon on the head stages `CoilCombineTransform` (head mount, `served: kspace`) and `SlabToChannel`, the double-angle `b1_map` on the head stage `DoubleAngleB1` (M8c; the stage alone validates the angle); `kspace` bitwise, recon and `b1_map` allclose (recon against a float64 scalar reference: 5.5e-7 at max 10.3, float32; against the owner: bound 1e-5 x max, `b1_map` 1e-3 absolute, `plane/datasets/test_bart.py`); a non-Cartesian `sampling` is refused by name on this family: its recon is the separate source `bart_kspace_radial` (T9), heads `NufftAdjointRecon` (T4's adjoint NUFFT) then `B0FromEcho` for `b0_from_echo`'s radial coil images; inert knobs refused by `plane_spec/bart_options.py` (`b0_from_echo` or a trajectory/density option on Cartesian, `delta_te` without `b0_from_echo`, `b1_nominal_flip_deg` without `b1_from_dam`) |
| 2 | BidsPairedDataset | bids_paired_dataset.py:144 | C | NIfTI | pair: `input` LF, `target` HF (1,X,Y,Z), `subject_id`, `contrast` | BIDS (subject, suffix) across fields | **ported** (`datasets/nifti_volume.rs`, family `bids_paired`), below; every option served; a non-NIfTI file raises by name |
| 3 | CineMRIDataset | cine_dataset.py:119 | D | NIfTI, npy, pt | file: frames in channels (T,·,·,·), `frame_order`, `n_frames` | sibling by suffix, or self | **ported** (`datasets/cine.rs`, family `cine`): NIfTI through row 2's read (`read_raw`, cast as it is permuted by `held_permuted`), `.npy`, a top-level `.pt` tensor; every option served, derived by `cine_options` (shell and spec); another suffix raises the owner's `ValueError` |
| 4 | ContrastAwareSubjectBuilder | contrast_aware.py:67 | C | via IO strategy | builder of #5, #38 | record paths, swap | **ported** in #5 and #38: its `build` is their families' item (`contrast_aware_paired`, `unpaired_domain`); its `detect_contrast` runs at construction in the plane shell; no other caller |
| 5 | ContrastAwarePairedDataset | contrast_aware.py:271 | C | NIfTI | record: `input`, `target`, `has_target`, field pair | manifest; bidirectional swap | **ported** (`datasets/nifti_volume.rs` `contrast_item`, family `contrast_aware_paired`, row 2's `NiftiImages`); the owner's stamp order, the swap, `allow_unpaired`, the field-strength pair, the NaN skip on the owner's record; `verify_contrast` logs the owner's keyword warnings at construction (the owner logs per item); `io_strategy` other than `nifti` and non-NIfTI files raise by name |
| 6 | ContrastGrid / ContentKey | contrast_grid.py:132,110 | H | filenames | no item (Sim2Rank reference grid) | (subject, contrast) | Python by design: configuration, a filename lookup for Sim2Rank; serves no item and reads no sample |
| 7 | CorticalSurfaceDataset | cortical_surface_dataset.py:64 | D | npy, GIFTI/CIFTI/curv | #12 dict + flatten grid | sibling grid file | **ported** as a configuration of row 12's family `fmri_volume` (no family of its own; shell `plane/datasets/cortical_surface.py`): a `.npy` grid companion is a `grid` link, read `.astype(float32)` and served as `_cortex_flatten_grid_override`; a GIFTI, CIFTI or FreeSurfer companion raises `NotImplementedError` by name at construction (no Rust reader; planned: readers under `core/` behind `reader::Reader`); no route, so no spec derivation |
| 8 | FieldRefDataset | field_ref_dataset.py:79 | D | NIfTI | file: `input`/`target` anatomy, `b0_map`, `b1_map` | shared field maps | **ported** (`datasets/nifti_volume.rs`, family `field_ref`, row 2's), below; every option served; a non-NIfTI file raises by name |
| 9 | FlowSample | flow_sample.py:24 | F | — | TypedDict of #10 | — | Python by design: a type declaration, no code runs per item |
| 10 | FlowSyntheticDataset | flow_synthetic_dataset.py:35 | F | synthetic | readout slice: `input`/`target` c64 (C,E,T,H,W), `mask`, `coil_maps`, `velocity` | input = target * mask | **ported** (`datasets/flow.rs` over `kernels/synth/flow_phantom.rs` and `masks/kt.rs`): the owner's `SeedPlan` seeds per (split, subject) and (split, slice) recorded per entry, Philox draws; distribution-equal (KS); from injected owner draws every key <= 8 eps32 x max (measured 1.3), mask and boolean planes exact; the creator's four refusals and the options are `plane_spec/family_options.py`'s (`flow_synthetic_split`), so they arrive at spec time |
| 11 | FMRIBoldSeriesDataset | fmri_bold_series_dataset.py:38 | D | NIfTI, npy | file: `input`/`target` (T,H,W,D), `tr`, `phase_encode_axis` | sibling by suffix | **ported** (`datasets/nifti_shapes.rs`, family `fmri_bold_series`, on row 2's `NiftiImages`); every constructor option served; the owner's `target_source` refusal kept; a missing sibling raises the owner's `FileNotFoundError` at the item; a volume of another format raises by name (the owner reads it through nibabel's float64 `get_fdata`) |
| 12 | FMRIVolumeDataset | fmri_volume_dataset.py:65 | D | NIfTI, npy | dict `image` (T,H,W,D), `tr` | none | **ported** (`datasets/fmri_volume.rs`, family `fmri_volume`): row 11's `_read_volume`, `_center_fit` through `kernels/math/gather`; every option served; no route, so no spec derivation; `target_shape` on a volume that is not 4-D raises by name (the owner broadcasts or raises) |
| 13 | IsmrmrdKspaceDataset | ismrmrd_dataset.py:78 | G | ISMRMRD | file: NUFFT RSS recon, `kspace`, `trajectory` | nominal sibling by glob | **ported** (`datasets/ismrmrd.rs`, source `ismrmrd`, on `core::ismrmrd`): reads only; the recon is the row's heads, `NufftAdjointRecon` (`transforms/project/nufft_recon.rs`: DCF and the `kernels::nufft` adjoint per coil, geometry and Pipe-Menon iterations pinned to `torchkbnufft`'s defaults) then `CoilCombineTransform` `rss_image`; `kspace` and the trajectories bitwise, recon within 2e-3 of the peak for `none`/`radial` (measured 7.2e-4, `plane/datasets/test_ismrmrd.py`); `iterative` is Pipe-Menon, not the owner's dense `IterativeDCF` (owner ruling 2026-12-09, a value change); a double or half plan refused at index build by stage name; nominal sibling resolved at construction, a nominal trajectory over other samples refused (its dimensions may differ); a recon past 16 GiB refused (corrupt `matrixSize`) |
| 14 | KspaceVolume / HeaderVoxel | kspace_volume_stack.py:169,97 | B | HDF5 | NEX-merged coil volume, voxel mm | content's repetitions | **ported** for I/O (`datasets/m4raw_group/merged.rs`, below): the repetitions read whole, held complex, the shape-consistent subset and the phase-aligned mean; the header voxel stays the owner's (Python, once per call); ESPIRiT/SENSE/p99 stay torch |
| 15 | CoilMapSource | m4raw_coil_map_source.py:36 | B | `.pt` | store: maps per group | group key | **ported** (read; `datasets/coil_maps.rs`, below): the `maps` tensor through the `.pt` reader, the owner's file checks once per store file; served on rows 16 and 37; `missing: estimate` raises by name (ESPIRiT stays Python) |
| 16 | M4RawRepetitionDataset | m4raw_dataset.py:791 | B | HDF5 | group or group x slice: `input`/`measured_kspace` (2C,H,W,S), NEX `target`, ids, `contrast_idx` | repetition groups; cross-contrast | **ported** (partial) for the single-contrast route, group and slice records, below; `input_repetition: random` served (keyed draw, below); the coil-map, shift and noise-covariance stores served (rows 15, 18, 19); raises kept: the cross-contrast route, `r2r`/`nullspace_r2r`, the per-worker estimates the stores replace (`nex_registration` without a shift store, a store miss under `estimate`/`fit`), `substitute_unreadable_groups` |
| 17 | InputRepetitionDraw | m4raw_input_repetition.py:89 | B | — | draw for #16 | — | **ported** in #16 (`datasets/m4raw_group/draw.rs`): keyed on (scope root, pass, item); distribution-only (the owner's stream is unkeyed per process) |
| 18 | NexShiftStore | m4raw_nex_shift_store.py:96 | B | JSON | store for #16 | shift key | **ported** in #16 (`datasets/m4raw_group/stores.rs`, below): read once by the owner's store, the group's shifts in the entry, applied by `kernels/shift`; a miss under `estimate` raises by name |
| 19 | NoiseCovarianceStore | m4raw_noise_covariance_store.py:119 | B | JSON | store for #16 | covariance key | **ported** in #16 (`datasets/m4raw_group/stores.rs`, below): read once by the owner's store, served as the `noise_covariance` stamp; a miss under `fit` raises by name |
| 20 | OrderedPairDraw | m4raw_pair_draw.py:63 | B | — | draw for #16 | — | **ported** in #16 (`datasets/m4raw_group/draw.rs`): keyed on (`pair_seed`, pass, item) through `rng::Stream`, pairs numbered as `ordered_pair_from_code`; distribution-only (the owner draws from NumPy PCG64) |
| 21 | M4RawRepetitionTripletDataset | m4raw_repetition_triplet.py:56 | B | HDF5 | (subject, slice): (3,H,W,1) noise-unit RSS | two reps per contrast | **ported** (`datasets/m4raw_group/rep_contrasts.rs`, kernel `kernels/shift.rs`), below; every option served |
| 22 | ContrastiveViews | m4raw_triplet_dataset.py:99 | B | — | draw for #23 | — | **ported** in #23: the fixed rotation bitwise, the training pair keyed on (scope root, pass, item); distribution-only (the owner draws from torch's global generator) |
| 23 | M4RawTripletDataset | m4raw_triplet_dataset.py:128 | B | HDF5 | slice: `input`/`target` (3,H,W,1), views | T1/T2/FLAIR by name | **ported** (`datasets/m4raw_group/contrasts.rs`), below; every option served |
| 24 | MetaEvalCleanRefsDataset | meta_eval_clean_refs.py:28 | I | `.pt` | `(stem, float[C,H,W])` | none | **ported** (`datasets/clean_refs.rs`, family `meta_eval_clean_refs`): the crate's `weights_only` unpickler picks the owner's tensor (`image`, `clean`, first other value; `coil_axis`), `_as_channel_slice`'s checks and permutation, `.float()` in one `held_permuted` pass; a non-tensor gives `None`; a caller's `loader` raises by name; no route, so no spec derivation |
| 25 | MetaLearningDataset | meta_learning_dataset.py:24 | I | wraps a dataset | support/query stacks | sampled from base | **ported** (train loader only, as the owner): task draw `datasets/meta_task.rs` keyed on (run seed, role, task, pass), mask and FFT as the stage `MetaTaskUndersample` (`transforms/project/meta_task.rs`, slot `acquire`, mask permutation `rng/torch_perm.rs`), wrapper `plane/meta_task.py` over any plane base with flat keys `support_input`/`support_target`/`query_input`/`query_target` (`(S, C, H, W, D)`) and `acceleration`; 2e-6 given the owner's draws on 2-D inputs, target bitwise; the queue route refused by name (below) |
| 26 | MRIxFieldsPairedDataset | mrixfields_dataset.py:438 | C | NIfTI | slice/pair dict `input` (1,H,W), `target`, `field_strength`, `contrast_id` | pairing groups, 7 policies | planned (C) |
| 27 | _VolumeLRU | mrixfields_dataset.py:229 | C | — | cache for #26 | — | planned (C), byte-bounded |
| 28 | OracleBssfpDataset | oracle_bssfp_dataset.py:70 | D | NIfTI | stack (2N,H,W,1), `b0_map` | shared B0 | **ported** (`datasets/nifti_shapes.rs`, family `oracle_bssfp`, on row 2's `NiftiImages`); every constructor option served; a non-NIfTI file raises by name; a 4-D stack with a singleton axis raises the owner's `ValueError` (reproduced, not fixed: `NiftiStrategy`'s permute runs first); the instantiator's `enabled` refusal and the options are `plane_spec/family_options.py`'s (`oracle_bssfp_split`) |
| 29 | BurgersDataset | pde_synthetic.py:219 | F | synthetic | (1,N,1,1) u0 / uT | IC → solution | **ported** (`datasets/burgers.rs`, `grf.rs`; `kernels/fft` `Conv::Plain`): item seed `derive_seed(run_seed, "data_sample", ["pde_synthetic|burgers_1d|<split>|<i>"])` (the owner's `seed_offset + i` collided across splits and ignored the run seed), Philox draws; distribution-equal (KS); from injected owner draws the field <= 2e-6 and the solve <= 2x the owner's own one-ulp sensitivity (measured per case); N past the explicit-Heun limit `dt nu (pi N)^2 > 2` (about 318 at the defaults) raises at construction and an item whose solution is not finite raises, so the owner's NaN (N >= 256) is never served |
| 30 | DarcyDataset | pde_synthetic.py:273 | F | synthetic | (1,H,W,1) a / u | a → u | **ported** (`datasets/darcy.rs`; band Cholesky in `kernels/linalg/chol.rs` where the owner calls SuperLU): as row 29; the solve <= 2x the owner's one-ulp sensitivity |
| 31 | PngPairedDataset | png_paired_dataset.py:85 | C | PNG | pair (1,H,W,1), opt. lesion | common name | **ported** (`datasets/png_pair.rs`), below; every option served |
| 32 | PreprocessedMRIDataset | preprocessed_dataset.py:89 | I | pt, npy, NIfTI | `input`/`graph`, `target` | stem ids | **ported** (`datasets/preprocessed.rs`, family `preprocessed`), below: the index, filters and split are the owner's (the shell builds the owner); every task, artifact and output domain; `graph` through the owner's `image_to_graph` (a Python step, no Rust graph kernel); derived by `preprocessed_options` (shell and spec) |
| 33 | QuantitativeMapDataset | quantitative_dataset.py:137 | D | NIfTI, npy, pt, DICOM dirs | record: contrasts, maps | inputs → maps | **ported** (`datasets/quantitative.rs`, family `quantitative`): DICOM directories through the crate's DICOM reader (the owner's native route; slice order along the normal, as there), NIfTI as `get_fdata` then `float_dtype(stored)` (through float64), `.npy`/`.pt` `as_float`; `torch.cat` with float promotion; `units: normalized` on `kernels::norm::minmax`; derived by `quantitative_options` (shell and spec); refused by name: a scaled NIfTI held other than float32, `normalized` on a float16 map |
| 34 | RecordedSubjectsDataset | recorded_subjects.py:18 | I | in memory | base item + `split_records()` | — | Python by design: routing, returns the base dataset's item untouched |
| 35 | SliceDataset | slice_dataset.py:80 | C | npy (2,H,W) | slice: `input` ULF, `target` HF (1,H,W,1) | channels of one file | **ported** for `.npy` (`datasets/slice_npy.rs`), below; the other `load_tensor_from_file` formats raise by name |
| 36 | SliceVolumeDataset | slice_dataset.py:255 | I | wraps a volume dataset | K-slice window | (base, start) map | **ported** (`plane/datasets/slice_volume.py` over any plane base; header shape through `nifti_disk_shape`), below; another nibabel header format raises by name |
| 37 | UniversalMRIDataset | universal_dataset.py:133 | A | HDF5 (also NIfTI/DICOM routes) | record (file or slice), below | target = input | **ported** for `fastmri_h5`, every coil mode and the composable plan; `coil_map_source` (`keep_measurement`) served through the row-15 reader; raises kept: crop-or-pad (its line-support remap stage does not exist in Rust yet; FFT and crop do), `missing: estimate` on the map store, a loaded `sensitivity_path` (an HDF5 read the Rust readers cover; not done); **ported** for `io_strategy: nifti` (the `nifti` and `nifti_paired` routes, `datasets/nifti_volume.rs`, family `universal_nifti`, below) with what those routes pass; **ported** for the `dicom` route (`io_strategy: nifti` over whole DICOM series directories, `datasets/universal_dicom.rs` on the crate's DICOM reader; a single or legacy multi-frame file and a sliced series raise, as in the owner, below) |
| 38 | UnpairedDomainDataset | unpaired_domain_pair.py:28 | C | NIfTI | `input` A, `target` B | random B draw | **ported** (`datasets/unpaired.rs`, family `unpaired_domain`, row 5's read): the B draw keyed on (scope root, pass, item), op `unpaired.domain_b`, distribution-only (the owner draws from `random.Random(worker seed)`); derived by `unpaired_options` (the spec's kind of the unpaired training split); `io_strategy` other than `nifti` and non-NIfTI files raise by name |
| 39 | VendorTaggedDataset | vendor_tagging.py:47 | I | wraps M4Raw | base + `vendor_id` | path → vendor | **ported** (I): the family option `vendor_ids` (bool) of `m4raw_repetition` (`datasets/m4raw_group/vendor.rs`), derived in `m4raw_options` from `data.multi_contrast.vendor_map` being non-empty, so shell and spec agree and the plan digest carries it; per entry a `vendor_id` stamp the instantiator computes once with the owner's `vendor_ids_by_path` (its build-time refusals kept), served last as an int64 0-d tensor; an entry without one raises the owner's `KeyError` text at index build (the owner raises at the item), and a stamp without the option raises; the plane `VendorTaggedDataset(dataset, vendor_by_path)` (`plane/datasets/vendor_tagged.py`) re-indexes a plane M4Raw dataset with the stamps and the option instead of wrapping its items. The stamp is looked up by the entry's path, so a drawn repetition carries its group's vendor where the owner looks up the drawn file. The option stays on the M4Raw `Decl` list; the table migration (A3) moves it |
| 40 | route table | registry.py:52, dataset_instantiator.py:83 | H | — | — | — | Python by design: routing, picks a class from configuration |
| 41 | index builders | index/*.py | H | manifests | records | pairing rules | Python by design: construction only (manifest reads, pairing rules, the records a split holds; no sample read); the one item-time call, `get_physics_vector`, runs once per record at construction in the row-32 and row-37 shells |
| 42 | split modules | splits/*.py | H | — | — | — | Python by design: configuration, decides which records each split holds; serves no item |
| 43 | staging | staging/*.py | H | filesystem | — | — | Python by design: copies files before the run; serves no item |
| 44 | synthetic subjects | dataset_instantiator.py:1138 | F | synthetic | `input` 0.5 z + 0.5, `target` input + 0.1 z' (1,H,W,D), `mri`, `physics` (1,4), `file_id` | target = input + noise | **ported** (`datasets/synthetic.rs`, family `synthetic`, on `pde_item`): draw `j` from `StageCtx::run_stream("synthetic", j)` (scope root alone: fixed for the run, as the owner's single draw); keys, order, shapes and dtypes the owner's; values distribution-equal (moments); a read outside a draw scope raises |

Counts (recounted 2026-12-14, release/0.1): ported 35 (rows 16 and 37, partial; rows 17 and 20,
the draws of row 16; rows 15, 18 and 19, its stores; row 4, the builder of rows 5 and 38; rows 2, 3,
5, 7, 8, 10, 11, 12, 13, 14, 21, 22, 23, 24, 25, 28 to 33, 35, 36, 38, 39 and 44; row 35 for `.npy` only; row 1
for Cartesian sampling only), planned 2 (rows 26, 27), Python by design 7 (rows 6, 9, 34,
40 to 43: configuration, routing, a type or construction-time indexing, with no per-item data work),
not portable 0. Row 1 (radial) waits on `kernels/nufft` for its adjoint only.

**Planned options** (`datasets/planned.rs`). Each family lists the options its owner serves and
it does not, in the order the shell checks them, with the text of each refusal. A shell passes
such an option only where it would refuse it: through `DatasetIndex.refuse(family, options)`, at
the line where the Python check stood, so every other check keeps its place before or after it
and `refuse_unbuilt` still refuses. `family::parse` refuses a listed option before it reads any
other, so a real index that carries one raises the same `NotImplementedError`; a name a family
does not list raises `ValueError`. Listed: `UniversalMRIDataset` (`io_strategy` other than
`fastmri_h5`, `paired_io_strategy`, `image_domain_crop_or_pad`, `coil_map_source` with
`missing='estimate'`, a loaded `sensitivity_path`); `UniversalMRIDataset` on `nifti`
(`universal_nifti`: a non-nifti `paired_io_strategy`, a coil mode other than `none`, a
`coil_plan`, a map store, a loaded `sensitivity_path`, a non-NIfTI file); `BidsPairedDataset` and
`FieldRefDataset` (a non-NIfTI file); `M4RawRepetitionDataset` (the cross-contrast
route, the r2r target modes, `nex_registration` without a shift store, `coil_maps_missing:
estimate`, a published covariance without a store, `substitute_unreadable_groups`, the loader's
snapshot records); `SliceDataset` (a non-`.npy` file); `BartKspaceDataset` (a non-Cartesian
`sampling`). Two refusals stay in Python because they
depend on store contents only the owner's stores see at construction: a shift-store miss under
`nex_shifts_missing: estimate` and a covariance-store miss under `noise_covariance_missing: fit`
(`plane/datasets/m4raw.py::_stored`; `_refusal.planned` asks `family::not_ported` for the text).
Texts are pinned per option
(`tests/unit/data/plane/datasets/test_planned.py`).

**Row 37, `fastmri_h5`** (`datasets/kspace_h5.rs`, `spacing.rs`). Item keys in the owner's order:
`kspace_scale` float32 0-d (1.0); `kspace` (or `image` for a file without k-space, with `kspace` a
second image over the same tensor); `input` (the same image object); `target` (a new image over
the same tensor); `voxel_spacing_mm` float32 (2,) when the ISMRMRD header pins it; `physics`
float32 (6,); `source_path`; `has_target` bool; `path`; `file_id`; `subject_id`; `contrast_idx`/
`contrast_id` int64; `field_strength_target`, `field_strength` float32. Images are `(C, H, W, D)`
with D = slices of a volume or 1 for a slice record; complex64 (complex128 under `double`), or
float32 `(2C, H, W, D)` under `flatten`; `rss` gives float32 `(2, H, W, D')`, `rss_image` and
`magnitude` float32 `(1, H, W, D)` (`datasets/coil.rs`, `coil_plan.rs`, on `rss_threads` and the
centred FFT). `rss` on a whole volume follows `rss_volume_pairing`: the owner's
`"slice_interleave"` (`fft2c` reads the real RSS of an even slice count as re/im pairs of
adjacent slices, `D' = D / 2`, `fft_ops.py:69`) or `"zero_imag"` (`D' = D`); they agree on slice
records. Phase encode is the stored last axis, dim 2 of the item
(from the code; synthetic fixtures cannot measure it). Voxel spacing is read at construction, once
per file; the owner parses the header per item. The item, its images and the `Subject` are
built in Rust (`py/datasets_item.rs`, through `_plane_rebuild`, no `__init__`). Bitwise against the owner
(allclose where a coil mode runs an FFT)
(`tests/unit/data/plane/datasets/test_universal.py`); a slice item reads its slice only
(`native/tests/test_datasets_index.py`, read-syscall bytes).

Options (`datasets/options.rs`): the core reads every option by name, each one required (the
Python shells pass the defaults, `rss_volume_pairing="slice_interleave"` included), and raises on
a name no read asked for, so an option is served or refused, never ignored. `num_virtual_coils`,
`svd_calibration_lines`, `kspace_percentile` and `log_scaling` are the chain's (the owner stores
them unread): the shell raises on a non-default value where the chain does not apply it
(normalization off; a coil mode other than `svd`). Build: `derive` runs once per distinct
`(file, sliced)` over the distinct files on `scoped_par` threads without fixing the library's
thread count (a later `set_num_threads` still succeeds), results in entry order; the index
bytes are the same under 1 and 4 threads and in a forked child (`test_datasets_threads.py`).
What each thread test proves: every kernel an item calls on the dataset paths takes a literal
thread count of 1 (`fft2c`, `fourier_shift`, `phase_reference_rss`, `permute_threads`, `held_permuted`,
`magnitude_threads`), so the library's thread count cannot reach an item, and the item tests over
0, 1 and 4 loader workers (`test_m4raw_draw.py`, `test_m4raw_triplet.py`,
`test_m4raw_repetition_triplet.py`, `test_coil_maps.py`) prove independence from the loader's
worker threads only. The library count is varied where it is read: `derive` (above, a 18 KiB
fixture: `map_runs` splits by file, not by bytes, so `PAR_MIN_BYTES` does not apply) and the
`fourier_shift`/`shift_kspace` bindings (`native/tests/test_shift.py`, 4 MiB, above
`PAR_MIN_BYTES`, one interpreter per count since the first call fixes it). A
declared shape the file's stored bytes cannot hold raises at open, before the item is allocated
(`hdf5_data::check_stored`). The held cast raises on a pair it does not serve; it used to return the
array unchanged (an `as_float` of bfloat16 or integer data came back in its own dtype).

Throughput, `profile/dataset_universal.py`: one pass = every item once, batches returned as lists,
median of 5 passes after a warm-up, fresh child per row, two runs (run 1 / run 2), i5-1145G7, warm
page cache. Owner: `DataLoader` in-process (0) or with persistent worker processes, on h5py (default)
or the Rust reader (`SPECTRAMR_READER_BACKEND=native`); plane: `SubjectsLoader` in-process or with
threads. "peak" is the main process's VmHWM above its post-import level.

Small: 8 files of `(16, 4, 64, 64)` complex64, 128 slice items of 128 KiB, batch 4.

| side | workers | ms per pass | items/s | peak MiB |
|---|---|---|---|---|
| owner (h5py) | 0 | 103.7 / 103.7 | 1235 / 1235 | 5.1 |
| owner (h5py) | 1 | 229.4 / 235.3 | 558 / 544 | 1.6 |
| owner (h5py) | 4 | 121.2 / 127.5 | 1056 / 1004 | 1.9 |
| owner (Rust reader) | 0 | 64.1 / 68.6 | 1997 / 1866 | 10.8 |
| owner (Rust reader) | 4 | 113.5 / 115.9 | 1128 / 1105 | 1.9 |
| plane | 0 | 5.0 / 6.5 | 25827 / 19571 | 1.7 |
| plane | 1 | 6.0 / 5.9 | 21453 / 21626 | 2.4 to 2.6 |
| plane | 4 | 5.5 / 5.8 | 23436 / 22114 | 11.0 to 11.2 |

Realistic slice: 2 files of `(8, 16, 640, 368)` complex64, 16 slice items of 28.75 MiB, batch 2.

| side | workers | ms per pass | items/s | peak MiB |
|---|---|---|---|---|
| owner (h5py) | 0 | 148.9 / 136.1 | 107 / 118 | 119 |
| owner (h5py) | 1 | 241.5 / 241.8 | 66 / 66 | 1.7 |
| owner (h5py) | 4 | 169.5 / 169.6 | 94 / 94 | 1.9 |
| owner (Rust reader) | 0 | 122.5 / 110.6 | 131 / 145 | 150 |
| owner (Rust reader) | 4 | 168.7 / 156.3 | 95 / 102 | 1.9 |
| plane | 0 | 121.1 / 120.2 | 132 / 133 | 115 |
| plane | 1 | 82.0 / 90.0 | 195 / 178 | 173 |
| plane | 4 | 79.3 / 82.6 | 202 / 194 | 404 to 424 |

Against the owner in-process, which carries no worker IPC, the plane is about 20 times faster on
small items. That gain is per-item Python: a header parse, a torchio subject and a
`reconstruction_rss` read per item, against the plane's construction-time header pass and a
`Subject` built in Rust. On realistic slices the plane in-process ties the owner on the Rust reader
(120 against 111 to 123 ms), because the read dominates. Where the plane is not better: four
threads are no faster than one at either size. On small items the remaining GIL-held object
creation, about 40 µs per item, dominates; building each returned array with its shape and a
cached `torch.from_numpy` did not move it measurably (6 alternating runs per wheel, 0 workers:
median 7.25 ms per pass, range 6.3 to 9.8, against 7.9, range 5.8 to 11.6). On realistic items one thread already moves about
5.8 GB/s, an allocation zero-fill plus a copy from the page cache. The same 16 items over 8
files instead of 2 give 125.4 / 87.2 / 74.3 ms at 0 / 1 / 4 workers, so a per-file handle lock is
not the cap; memory bandwidth is the likely one, though that is not measured directly. Construction costs 13.5 ms for 64
files and 1024 records against about 0 ms for the owner, which defers that work to the items.

**Row 16, `M4RawRepetitionDataset` single-contrast route** (`datasets/m4raw_group/repetitions.rs`,
`m4raw_target.rs`, `kernels/repetition`; the combine is `coils::kspace::phase_reference_rss`). The owner
constructs the record list, the groups and its refusals (`open_files=False`); the index has one
entry per group or per (group, slice), group = patient id, links = the repetition files in the
owner's order. Item keys in the owner's order: `input` (`(2C, H, W, S)` float32 `[Re c0, Im c0, ..]`
from repetition 0; `(2, H, W, S)` under `rss`), `measured_kspace` (a new image over the same
tensor), then `target` and `kspace` (one image, two names) or `kspace_reps` under the n2n stack,
the optional `input_alt`, `heldout_a`/`heldout_b`/`heldout_b_present`, `target_alt`/
`target_alt_present`; stamps `contrast_idx` int64, `file_id`, `subject_id`, `repetition_group`,
`repetition_index`, `source_path`, `contrast`, `kspace_scale` float32 0-d 1.0, `kspace_normalized`
(a Python bool), `acquired_pe_support` (uint8 `LabelMap` `(1, H, W, S)`, under `rss` with
`phase_encode_axis`: the input's lines with energy per slice before the combine, through
`project::acquired`'s `lines`, bitwise), `slice_index` int64 on slice records. Identity affine.
`phase_encode_axis` outside `rss` is unread by the owner (`m4raw_dataset.py:2326`) and by the
plane; it is the run-wide acquisition axis, so it is not refused.
`input_repetition: random` (`datasets/m4raw_group/draw.rs`): the input is a drawn loaded repetition `k`,
moved to the front with the others in order, as `_nex_target` reorders (`m4raw_dataset.py:1994`);
`input_alt` is the owner's `(k + 1) % n` and the `rep_pair` target the drawn `j`, both at their
position after that reorder; the repetition-0 check runs only under `first` (`:2189`), and
`repetition_index`/`source_path` name the drawn file (the entry carries one value per link, only
under `random`, so `first` indexes keep their bytes). Draws are keyed on the active `draw_scope`'s
pass and the item index, rooted on `pair_seed` under `rep_pair`/`same_repetition` (the owner's
key, `m4raw_pair_draw.py:40`) and on the scope's root under `phase_aligned_mean` (the owner's
unkeyed per-process stream, `m4raw_input_repetition.py:121`, is replaced: ruling of 2026-11-29).
The stream is the plane stages' (`StageCtx::seed`, op `m4raw.input_repetition` or
`m4raw.repetition_pair`), so the draws equal the owner's in distribution only: at the same
`run.seed` the plane serves other repetitions than the owner. Given the plane's draw injected into
the owner, items match (bitwise where no FFT or phase rotation runs), and the drawn input is uniform
(`test_m4raw_draw.py`). Indexing outside a `draw_scope` raises under `random`; the plane loader
and queue open one per sample, a torch `DataLoader` does not. Targets: `complex_mean`
(sequential sum times `1/n`, bitwise torch's `mean(0)`), `phase_aligned_mean` and `rep_pair`
(`kernels::repetition::phase_align`, the angle summed in float64), `same_repetition`, leave-one-out with the
owner's fallback and refusal texts, the partial-load warning and the unreadable-group
`RuntimeError` texts. A drawn `input_repetition` is served as above (row 16). Parity: 11 option sets x
group/slice records, bitwise without a phase rotation or `rss`, otherwise allclose at
`2e-5 * max|want|` (`tests/unit/data/plane/datasets/test_m4raw.py`, 35 cases). Evidence
(`test_m4raw_evidence.py`): a slice item of 3 repetitions of `(18, 4, 256, 256)` complex64 reads
6 291 582 bytes for 6 291 456 of its own (owner identical); a split grouped on the index keeps
each patient on one side; batches through a plane chain and `SubjectsLoader` (0, 2 threads) are
identical to Python-rebuilt subjects.

Throughput, `profile/dataset_m4raw.py`: 4 T1 groups of 3 repetitions of `(18, 4, 256, 256)`
complex64, 72 slice items, batch 4, i5-1145G7, warm page cache; method as above.

| side | mode | workers | ms per pass | items/s | peak MiB |
|---|---|---|---|---|---|
| owner | none | 0 | 302.8 / 302.5 | 238 / 238 | 119 / 122 |
| owner | none | 1 | 437.9 / 415.1 | 164 / 173 | 1.6 |
| owner | none | 4 | 313.0 / 293.5 | 230 / 245 | 1.8 |
| plane | none | 0 | 242.3 / 231.1 | 297 / 312 | 45 / 47 |
| plane | none | 1 | 237.5 / 248.0 | 303 / 290 | 45 |
| plane | none | 4 | 255.3 / 260.8 | 282 / 276 | 151 / 138 |
| owner | rss, phase-aligned | 0 / 1 / 4 | 1451.6 / 1627.3 / 768.7 | 50 / 44 / 94 | 59 / 1.6 / 1.8 |
| plane | rss, phase-aligned | 0 / 1 / 4 | 1254.9 / 1252.5 / 451.4 | 57 / 57 / 160 | 25 / 27 / 86 |

The `rss` rows are one run. With `none` the item is a 6 MiB read and a mean, and the plane is
1.25 times faster in-process; threads do not help, the same memory-bandwidth limit as row 37. With
`rss` the per-item FFTs dominate: 4 threads are 2.8 times faster than one and 1.7 times faster
than 4 owner worker processes. Where the plane is not better: `none` with threads, and the
phase reference, which runs its FFTs on one thread per item.

Main-process peak with threads: at most `((workers * prefetch_factor + 1) * batch + workers) *
item_bytes`. The terms are the loader's in-flight window (`loader.py:183`), the batch being
consumed, and one item under construction per thread. For the realistic item that is 201 MiB at
1 thread (measured 173) and 633 MiB at 4 (measured 404 to 424). Each owner worker's `ru_maxrss` is about 765 MiB,
which counts pages shared with the parent after fork; PSS was not measured. Not measured: cold
page cache, network filesystems, the cluster.

**Row 23, `M4RawTripletDataset`** (`datasets/m4raw_group/contrasts.rs`). The owner's constructor runs
once (header protocols, `registration_valid_slices`, the noise fit `scan_noise_power`, the
exclusions and refusals); the entry links the subject's T1, T2, FLAIR files and carries each one's
`sqrt(sigma2)` and `sqrt(nex)` as derived values (computed by the owner, not stamped). Item keys
in the owner's order: `input` and `target` (float `(3, H, W, 1)`, target a copy: the heads make each
series' image-domain coil RSS / `sqrt(sigma2)` / `sqrt(nex)` in the held precision, `ConcatRole`
joins, `ContrastViews` slices), `subject_id`, `slice_index` (a Python int), the seven
protocol tensors (`acq_tr`, `acq_te`, `acq_ti`, `acq_esp`, `acq_refocus_deg` float32 `(3,)`;
`acq_etl`, `sequence_family` int64 `(3,)`), and with views `view_a`/`view_b` float `(1, H, W)`,
`contrast_idx_a`/`_b` int64, `subject_index` int64. Validation views are the owner's rotation;
training views draw one of the six ordered pairs keyed on the draw scope (op
`m4raw_triplet.views`). Allclose at `2e-5 * max|want|` in single and double precision; drawn views
given the plane's draw match, the pair is uniform (chi-square), the loader's thread count changes
nothing (`tests/unit/data/plane/datasets/test_m4raw_triplet.py`). Throughput: the M4Raw matrix below.

**Rows 15, 18, 19, M4Raw's stores** (`datasets/coil_maps.rs`, `m4raw_group/stores.rs`). What decides
whether a store entry may be served stays the owner's and runs once at construction: the
coil-map path, the absent-file refusal and `check_map_meta` once per store file
(`plane/datasets/coil_maps.py`; the owner checks the meta per item), and the two JSON stores'
lookups (`NexShiftStore.get`, `NoiseCovarianceStore.get`) once per group, so their errors keep
their texts and classes and move from the first item to construction. Coil maps: the item reads
the `maps` tensor through the `.pt` reader (a slice record reads its slice only), checks dtype,
rank, shape and slice range with the owner's texts, and serves on row 16 `sensitivity_complex`
`(C, H, W, S)` in the file's complex dtype and `sensitivity` (its `abs`, `magnitude_threads`),
then the `coil_maps_source` and `coil_maps_calibration` stamps; on row 37 (`keep_measurement`)
`sensitivity_complex` on the `kspace` image's affine, the four `coil_maps_*` stamps
(`coil_maps_estimated_from` read by the owner's `_maps_origin` once per file id) and
`measurement_grid` int64 `(H, W)`, with the owner's coil-count refusals per coil mode. Shifts:
the group's `(n, 2)` shifts ride in the entry; every repetition other than the input is
translated onto it once (`kernels::shift::shift_kspace`, the owner's float64 ramp rounded once),
which is the owner's `_register_to_anchor`/`_in_input_frame` result because it registers the
same repetition by the same shift wherever it reads it. A group with some but not all
repetitions loaded raises under registration (the owner looks the loaded subset up). Covariance:
the stored `(C, C)` complex64 `Sigma_n` rides as a float32 re/im stamp and is served as the
owner's tensor, bitwise. Refused by name: `coil_maps_missing: estimate`, `nex_registration`
without a shift root, a shift-store miss under `estimate`, a published covariance without a
store or a miss under `fit` (each is per-worker work the stores exist to remove). Equivalence:
maps and covariance bitwise; a registered item allclose at `2e-5 * max|want|` as row 16 (the shift's
multiply is within 2 ulp of torch's) (`test_coil_maps.py`, `test_m4raw_stores.py`).

**`kernels/shift.rs`** (new): `centred_freqs` (moved from `degrade/kspace.rs`, which now calls
it, with `cis`), `shift_kspace` (`m4raw_registration.shift_kspace`) and `fourier_shift`
(`subpixel_registration.fourier_shift`, 2-D, one shift per plane, on `kernels::fft`). Nothing
existing applied a translation ramp outside the degradations' private multiplier driver, which
takes a degradation context. Golden `native/tests/goldens/shift_golden.npz`
(`gen_shift_golden.py`): `shift_kspace` within `2 eps |k|` per element (the ramp agrees exactly,
glibc `cos`/`sin` of the float64 phase on both sides; torch's complex multiply is unfused in its
vector body and contracted in its scalar tail, which elements are which depending on the
instruction set), `fourier_shift` within `2e-6 * max|want|` in complex64 (torch's float32 `cos`/`sin` are
SLEEF, 1 ulp of the ramp is 6e-8 of a plane's norm, a float32 FFT pair about `eps * log2(H W)`)
and `2e-7` in complex128 (`native/tests/test_shift.py`).

**Row 21, `M4RawRepetitionTripletDataset`** (`datasets/m4raw_group/rep_contrasts.rs`). The owner's
constructor runs once (the registered triplet's records, exclusions and protocols, the
repetitions, each contrast's rigid fit, each repetition's `scan_noise_power`); an entry links
every repetition under its contrast's role and derives the fits `(3, 3)` and each link's
`sqrt(sigma2)`. Per contrast two repetitions: the first two (`deterministic=True`), or an
ordered pair of distinct ones keyed on the draw scope (op `m4raw_rep_triplet.pair.<contrast>`),
uniform as the owner's global `random.sample` (distribution-only; given the plane's draw the
items match). Per repetition the slice `s - offset` (a negative one raises the owner's
`IndexError`); the heads of row 23 take the acquired fraction (`AcquiredNoisePower`), the move into
the T1 frame (`RepetitionRegister`: `ifft2c`, `fourier_shift`, `fft2c`) and the RSS. Keys: `input`,
`target` `(3, H, W, 1)`, `noise_power` float32 `(3,)` (bitwise), `subject_id`, `slice_index`, the
protocol tensors. Allclose at `2e-5 * max|want|` in single and double precision, on whole-pixel
and sub-pixel fits (`tests/unit/data/plane/datasets/test_m4raw_repetition_triplet.py`).

**M4Raw throughput matrix** (`profile/dataset_m4raw_matrix.py`, i5-1145G7, one niced process,
batch 4, torch 1 thread, a fresh child per row, median of 3 passes after one dropped warm-up).
Data: 4 groups x 3 repetitions of `(18, 4, 256, 256)` complex64 (72 slice items) and 4 triplet
subjects; `rep_first` is `rss` + `phase_aligned_mean`, `rep_random` adds `input_repetition: random`
and `phase_encode_axis: -1`; `tri_none`/`tri_drawn` are the triplet without and with drawn views.
`contig` is one contiguous dataset, `colgz` the released files' column chunks `(18, 4, 256, 1)`
under gzip 4. Items/s, with peak RSS in MiB (the child's `ru_maxrss` plus its largest worker's)
in brackets; the owner reads through h5py, which the read cache does not reach. Workers are
processes for the owner, threads for the plane.

| layout | config | owner w0 | owner w4 | plane, cache off, w0 | w4 | plane, cache on (512 MiB), w0 | w4 |
|---|---|---|---|---|---|---|---|
| contig | rep_first | 52.0 (1821) | 96.8 (1820) | 70.2 (1678) | 193.6 (1675) | 70.0 (1675) | 186.2 (1676) |
| contig | rep_random | 50.1 (1820) | 90.5 (1821) | 65.8 (1679) | 188.7 (1680) | 66.1 (1678) | 170.4 (1681) |
| contig | tri_none | 108.1 (2266) | 167.4 (2287) | 162.7 (2260) | 387.7 (2277) | 164.3 (2265) | 388.1 (2265) |
| contig | tri_drawn | 104.8 (2274) | 156.7 (2263) | 162.2 (2255) | 389.7 (2261) | 161.4 (2284) | 385.2 (2278) |
| colgz | rep_first | 2.3 (1830) | 6.8 (1829) | 3.9 (1684) | 12.8 (1689) | 41.0 (1993) | 125.7 (2055) |
| colgz | rep_random | 2.3 (1829) | 7.2 (1828) | 3.9 (1685) | 12.9 (1685) | 39.4 (1990) | 119.6 (2055) |
| colgz | tri_none | 2.3 (2254) | 7.4 (2291) | 4.1 (2279) | 13.4 (2263) | 62.1 (2266) | 195.3 (2384) |
| colgz | tri_drawn | 2.3 (2248) | 7.4 (2277) | 4.1 (2263) | 13.4 (2250) | 61.9 (2273) | 194.9 (2337) |

One worker matches no workers on both sides (owner 49.4 / 47.0 / 99.2 / 97.0 contig, 2.2-2.3
colgz; plane within 1 % of w0). On the column-chunked files the reviewer's suspicion holds: a
slice item decodes every chunk of all 18 slices, so without the cache the plane serves 3.9-4.1
items/s (the owner 2.3); with the cache on, 39-63 items/s at one thread and 120-195 at four (10x
to 15x), for 300-370 MiB more peak. On contiguous files the cache changes nothing (within run
spread). The random input and the phase-encode support cost 5-6 % at one thread.

**Row 35, `SliceDataset`** (`datasets/slice_npy.rs`). The shell keeps the owner's file
resolution and refusals (no directory, no files) and runs the owner's name parse once per file
(`extract_contrast_from_filename`, the subject and `slice<N>` tokens); the item reads the `.npy`
file whole (`core::npy`, which now reads float16 as `np.load` does; it refused it), checks it is `(2, H, W)` with the owner's text, casts it once to the
plan's float (`coil::as_float`; `held` now also takes integer sources, torch's casts) and serves
`input` and `target` `(1, H, W, 1)`, identity affine, then `contrast`, `contrast_idx` int64,
`subject_id`, `slice_num` (a Python int) and `file_id`. A file the owner reads through another
`load_tensor_from_file` format (`.pt`, NIfTI, HDF5) is refused by name at construction; the
owner serves it. Bitwise for float16/32/64, int16 and uint8
files under `single`, `double`, `half` and `header`, and the loader's thread count (0, 1, 4)
changes nothing (`tests/unit/data/plane/datasets/test_slice_npy.py`).

**Row 31, `PngPairedDataset`** (`datasets/png_pair.rs`). Records come from the owner's
`build_png_paired_index`; the entry's path is the LR file, `target` and `lesion` are links. Each
PNG is decoded to Pillow's `convert("L")` luma (`core::png_luma`) and divided by 255 in the plan's
float (float16: divided in float32 and rounded once, as NumPy's float16 loop). Keys: `input`,
`target`, `lesion` (a `LabelMap` of the same float values, as the owner serves it) and `stem`.
Bitwise against the owner's Pillow path for grey, 16-bit, RGB, RGBA and palette files in all
four precision modes, with and without a lesion (`test_png_paired.py`).

**Row 14, `load_kspace_volume`** (`datasets/m4raw_group/merged.rs`, `plane/datasets/kspace_volume.py`).
The plane function keeps the owner's order: the volume-content checks, every repetition's header
voxel (`content_header_voxel`, the owner's regex parse, before any k-space read), then the item:
each `rep` link read whole and held complex (`held_kspace`, which is `kspace_to_held_complex`'s
rule), a coil-less `(S, H, W)` file given one coil, another rank refused with the owner's text;
the shape most repetitions share (`_select_consistent_reps`' ranking, first seen on ties), the
others dropped with the owner's warning; each kept repetition phase-aligned onto the first and
averaged (`kernels::repetition::phase_aligned_mean`, run by the head stage `RepetitionAverage`). `KspaceVolumeDataset`
serves that merge per content key as `kspace` `(S, C, H, W)` and `n_reps`; ESPIRiT, SENSE and the
p99 stay the owner's torch code. Equivalence: the merge allclose at `2e-5 * max|want|` in single
and double precision (the inner products are float64 sums where the owner sums in the data's
precision); given the same merge the `KspaceVolume` equals the owner's field by field
(`test_kspace_volume.py`).

Throughput of rows 35, 31 and 14, `profile/dataset_rows_c.py`: 256 `.npy` slices `(2, 256, 256)`
float32, 256 PNG pairs 256x256 grey, 2 contents of 3 repetitions `(18, 4, 256, 256)` complex64;
one niced process on the i5-1145G7, torch 1 thread, a fresh child per row, median of 5 passes
after a warm-up, batch 4 returned as lists; workers are processes for the owner, threads for the
plane. Items/s, with the main process's peak above its post-import level in MiB. One run.

| row | owner w0 | owner w4 | plane w0 | plane w4 |
|---|---|---|---|---|
| 35 `SliceDataset` | 5547 (6.2) | 1925 (1.9) | 9527 (6.0) | 16542 (18.8) |
| 31 `PngPairedDataset` | 1226 (6.5) | 1774 (1.7) | 3230 (5.8) | 10882 (19.1) |
| 14 merge per content | 4.7 (334) | - | 9.3 (256) | - |
| 37 `nifti_paired`, slice records | 142 (3.9) | 363 (2.1) | 268 (2.7) | 958 (9.7) |
| 2 `BidsPairedDataset`, whole pairs | 85 (36.6) | 192 (1.9) | 124 (36.6) | 314 (83.0) |

The NIfTI rows (one separate run of the same script restricted to them, 2026-12-06, median of 5): 16 pairs of
`(128, 128, 32)` int16 `.nii.gz`; row 37 serves 512 slice records of pairs (each a gzip
inflate up to the slice on both sides, read cache off), row 2 the 16 whole pairs. Row 14 times the owner's reads and `nex_merge` against the plane item; ESPIRiT, which follows on
both sides, is not timed. The owner's worker-process peaks were not separated from the parent's
pages (`RUSAGE_CHILDREN` reports the forked parent's ~770 MiB), so they are not compared. Not
measured: a second run, cold page cache, the cluster.

**Row 37 on `nifti`, rows 2 and 8** (`datasets/nifti_volume.rs`). The routes `nifti` and
`nifti_paired` build `UniversalMRIDataset(io_strategy="nifti", paired_io_strategy="nifti" or
None)`; the plane shell picks the `universal_nifti` family for `io_strategy` `nifti` or
`paired_nifti` (the factory's two names for `NiftiStrategy`). The item reads the entry's file
through the NIfTI reader (`core::nifti_source`), whole or `(Ellipsis, slice_index)` on the last
on-disk axis, and a paired entry's `target` link with the same selection; it holds the read as
`.to(float_dtype(stored))` (a complex file keeps its real part, torch's cast), lays it out as
`NiftiStrategy.load` does (`(X, Y)` -> `(1, X, Y, 1)`; `(X, Y, Z)` -> `(1, X, Y, Z)`, or after a
slice `(X, Y, C)` -> `(C, X, Y, 1)`; `(X, Y, Z, C)` -> `(C, X, Y, Z)`, one `permute_bytes` from
the reader's Fortran order). Keys in the owner's order: `kspace_scale` float32 0-d 1.0, `image`
(the header affine), `kspace` (a new image over the same tensor), `input` (the same object),
`target` (its own file, keeping its own affine when `np.allclose` to the primary's, else the
primary's, as `_enforce_consistent_affines`; or a new image over the primary), then the row-37
stamps (`physics`, `source_path`, `has_target`, `path`, `file_id`, ...). No `voxel_spacing_mm`
(the strategy returns no header). Refused by name: a 5-D or wider read (the owner serves
`tensor[0]` of it; rows 2 and 8 raise `ValueError` there, as their owners' image constructor does), and at construction what the routes never pass (above) and a file that is not
`.nii`/`.nii.gz` (the owner's facade would read it as its own format). `image_domain_crop_or_pad`
raises the owner's `ValueError` text at construction instead of at the item. `BidsPairedDataset`
reads each record's `input` and `target` whole the same way, with the identity affine on both (the
owner passes none), then `subject_id` and `contrast`; `FieldRefDataset` is the same family
(`NiftiImages`): its anatomy as `input`, a copy as `target` (the owner's `clone()`, its own
storage), then `b0_map` and `b1_map` when the record names them. Bitwise against the owners for 2-D to 4-D
files, whole and sliced, int16, uint8, uint16, float32, float64, scaled int16 and complex64,
`.nii` and `.nii.gz`, paired and unpaired, in all four precision modes, and the loader's thread
count (0, 1, 4) changes nothing (`test_universal_nifti.py`, `test_bids_paired.py`,
`test_field_ref.py`). No float64
scaling site: `NiftiStrategy` scales a slice in float64 and rounds once to float32, which the
reader reproduces; it never returns `get_fdata` float64.

**Row 36, `SliceVolumeDataset`** (`plane/datasets/slice_volume.py`). The owner's wrapper does not
take a plane base unchanged: it builds `tio.Subject`s, which refuse plane images ("A subject without
images cannot be created"). The plane class keeps the owner's control flow: the window map from a
record's `shape` (canonicalised) or the on-disk header shape `shape[slice_axis]` (`nifti_disk_shape`,
the NIfTI reader's header parse, no voxel read; the owner uses nibabel), else one base load; the
per-volume LRU and `redraw`; the depth-last canonicalisation; each image key windowed with
`index_select` and copied on its own (the base's `input`/`kspace` aliases are not kept, as the
owner), then the base's non-image keys, then `slice_index`; the history dropped. The window is a
copy torch already does on the item it is handed; no Rust was added for it. Plane differences: the
cache is shared by the loader's threads and locked; the `redraw` quota counts one worker
(`get_worker_info` is None under threads); a base load inside a draw scope draws under
`volume<base_idx>` in the scope's pass and seed, so the volume a window sees does not depend on
which window loaded it (the owner's base draws follow the loading worker's generator:
distribution-only). Equivalence over the `nifti` and `nifti_paired` bases: same window map and
items bitwise (keys, order, classes, dtypes, shapes, bytes, affines, aliasing), slab depth 1 and 2,
`redraw` on and off, record shapes with a transposed volume canonicalised; under a random base
transform, `cache_size=1` and a shuffled loader, 0, 1 and 4 threads give identical batches
(`tests/unit/data/plane/datasets/test_slice_volume.py`). Owner defect reproduced, for a ruling: the
header path counts windows on the last on-disk axis, not the item's depth. A 2-D file gets
`Y // K` windows of a depth-1 item (every window past the first raises `IndexError`, on both); a
4-D `(X, Y, Z, C)` file gets `C // K` windows of a depth-`Z` item (the rest are never served); the
record-shape path canonicalises, the header path does not.

**Row 32, `PreprocessedMRIDataset`** (`datasets/preprocessed.rs`, `plane/datasets/preprocessed.py`).
The shell builds the owner, so artifact discovery, the manifest filters, the pairing by subject
id, the split, `max_samples` and the output-domain refusals are the owner's code (no sample is
read there), and keeps its records. Per record it resolves once what the owner's builder resolves
per item: `physics` (`get_physics_vector` of the input's file name), `source_path`, `subject_id`,
`task_type` and, under `load_statistics`, the statistics JSON (a plain dict stamp; `Meta` entries
now take str-keyed dicts). The item reads `target` first (the owner's order, so its error raises
first), then `input`, then the coil maps: a k-space role (`kspace_roles`, from
`preprocessed_options`) as `_stored_kspace_to_torchio` lays it out (`(S, H, W)` -> `(1, H, W, S)`,
`(S, C, H, W)` -> `(C, H, W, S)`, an HDF5 file's `kspace` dataset as stored, another rank the
owner's `ValueError` text), any other role as `_ensure_4d_tensor(load_tensor_from_file(...))`:
`.pt`/`.npy`/HDF5 floats held in the plan's dtype, integers and complex as stored (`_hold_real`),
NIfTI as `get_fdata(dtype=compute).to(float_dtype(stored))` on its disk axes, HDF5 through the
owner's key rule (the single dataset, else the first preferred key, else its `ValueError`), a
5-D tensor's first block. `sensitivity` is `|maps|` (complex64 `hypot` rounded once, a real
float's sign bit cleared, an integer's `wrapping_abs`), `sensitivity_complex` the maps; identity
affines everywhere. The transform runs next, then the output domain as the owner's: `kspace_2ch`
through the native `complex_to_channel_stacked_into`, `graph` through the owner's
`image_to_graph` (kept as a Python step: index arithmetic and a view for the grids, a patch mean
for `patch_graph`; its Rust home is the planned `GraphEncodingTransform`, transforms row 58, not a
second implementation here). Not ported, unreachable from the owner's record: the builder's
`mask_path` and metadata-key branches. Differences: an unreadable statistics file raises at
construction (the owner drops it, `except Exception`); a scaled NIfTI held as float64 and a
bfloat16 tensor are refused by name; a `graph` of a NIfTI input is served where the owner's grid
`.view` raises on its non-contiguous `get_fdata` tensor (equal to the owner's `image_to_graph` of
that tensor made contiguous). Equivalence: bitwise for every task, k-space as `.pt` and
HDF5, NIfTI int16 (scaled outside `double`), float64 and uint8, `.pt` float32/float64 and `.npy`
float16 images, coil maps, statistics and every output domain, in all four precision modes;
complex128 maps' `sensitivity` within 1 ulp (libm `hypot`) (`test_preprocessed.py`).
Measured 2026-12-07 (one niced process per implementation, 1 thread, median of 20 items after 2
warm-ups, 3 subjects of 16x4x256x256 complex64 k-space, a 256x256x16 int16 NIfTI target and
4x256x256x16 complex64 maps): `image` output 46.2 ms against the owner's 58.6 ms (74.5 ms with its
views made contiguous), `kspace_2ch` 55.9 ms against 73.3 ms; peak RSS 1012 and 1044 MiB against
1041 to 1046 MiB (no import floor was measured; the harness is not committed).

**Row 37 on `dicom`** (`datasets/universal_dicom.rs`). The `dicom` route builds the same
`UniversalMRIDataset(io_strategy="nifti")` as `nifti` (`dataset_instantiator.py:109`), so
`NiftiStrategy.load` reads a DICOM file or series through the reader facade; `DicomStrategy` is not
reached. The shell admits a path the facade resolves to its `dicom` reader (`resolve_reader`, no
second sniffer) and still refuses any other non-NIfTI format by name. The item reads it with the
crate's DICOM reader (`core::dicom_plan`, raw samples or float64 where a slice is rescaled, slices
along the normal), held as `.to(float_dtype(read))`, laid out by rank as the strategy does without
the NIfTI axis reversal, with the reader's LPS affine; the rest is `universal_nifti`'s item.
Bitwise against the owner on the native reader backend for whole series (raw and rescaled, paired
and unpaired, all four precision modes; `test_universal_dicom.py`). The owner serves nothing else
on that backend: a sliced series raises the reader's `no Ellipsis` selector error (the plane raises
the same text), and a single file or legacy multi-frame file, which the reader gives no affine,
raises `ValueError: Affine shape must be (4, 4), not ()` (the plane refuses it by name). On the
python backend the owner reads through pydicom (slices by `InstanceNumber`, a spacing affine),
which the plane does not reproduce. A read of 5 or more axes is refused by name.
Measured as row 32 (three 64-slice 256x256 int16 series): 8.14 ms per item against the owner's
8.36 ms, peak RSS 951 against 949 MiB; both read through the same Rust reader, so the item
assembly is the only difference.

**Row 25, `MetaLearningDataset`**. The director wraps the training dataset in it
(`data_pipeline_director.py:957`, train only), whose items are Subjects; the owner takes
`item["target"]` (an image, not a tensor) into `torch.tensor(...)`, which raises `RuntimeError:
Could not infer dtype of ScalarImage` for a TorchIO and for a plane Subject alike (probed
2026-12-07). Only a base that returns a dict of tensors runs, and there the mask is built for the
last two axes of the target (`(W, D)` of a `(C, H, W, D)` image). The plane serves a batch-layer
wrapper over any plane base (`plane/meta_task.py`, train loader only, as the owner) and masks the
image's `(H, W)`. The task draw (`datasets/meta_task.rs`) is keyed on (run seed, loader role, task
index, pass index); the pass index is in the key on purpose, since the owner draws a new task at
every call. Draw 0 picks the acceleration, draws `1..` a sparse Fisher-Yates over the base, so the
draws equal the owner's `random.choice`/`random.sample` in distribution only. The stage
`MetaTaskUndersample` (slot `acquire`) reads the first of `hr`, `target`, `kspace`, quantises the
acceleration onto the owner's ladder and applies the owner's linear mask, whose permutation
(`torch.randperm` under seed 99999) is reproduced bitwise by `rng/torch_perm.rs` (MT19937 and
torch's small-`n` Fisher-Yates), then `fft2c`, mask, `ifft2c`, `abs`; float32 and float64 only.
Parity given the owner's draws (`tests/unit/data/plane/test_meta_task.py`, 2-D inputs, accelerations
2 to 64): `task_target` bitwise, `task_input` within 2e-6. An item has flat keys `support_input`,
`support_target`, `query_input`, `query_target` and, with factors, a float64 `acceleration`;
`MetaLearningTrainingStrategy` reads `input`/`target` and cannot consume them. The queue route and
unknown `task_params` keys are refused by name. Measured on an E5-2680 v4, one thread, 320x320
float32 slices, support 4 + query 4, acceleration 4: 44.0 ms per task against the owner's 69.2 ms
(stage alone 5.10 ms per item against 8.23 ms). The options are an option list until A3 moves this
dataset onto the option table.

**Shared read, Fortran `.npy`** (`datasets/steps.rs`). `read_file` and the other `steps` reads
allocated the reader's logical shape and copied its bytes in, ignoring `Layout::order`: a
`fortran_order: True` file came back with its elements transposed in memory (seen on a 3x4 file:
the C-order reference and the read differed). Every `.npy` family read through it (rows 3, 7, 11,
12, 33, 35). The read now goes into the reversed shape and one `permute_bytes` gives `numpy.load`'s
order; C-ordered files are read as before. Tests: `tests_steps.rs` (2-D to 4-D, 1-D, little and
big endian), `test_slice_npy.py` (Fortran files of four dtypes bitwise against the owner).

The config route `npy_slice` is row 35: `_create_npy_slice_dataset` builds `SliceDataset`, which
the plane serves under its family name `slice_npy`. No registry maps a `dataset_type` to a family
(the plane is not wired), so nothing refuses `npy_slice` as an unknown kind; no alias was added.

### Owner decisions (dataset classes)

Behaviour of the Python owners that looks like a defect, reproduced as the default and listed here
for a ruling:

- **Real RSS through `fft2c`.** `kspace_coil_transforms.py:346` and the fastMRI `rss` coil mode
  hand a real RSS to `fft2c`, whose `_to_complex` (`fft_ops.py:69`) reads an even slice count as
  re/im pairs of adjacent slices: a volume of D slices comes back with D / 2. The correct rule
  (`zero_imag`) is available on the dataset (`rss_volume_pairing=`) and the stage
  (`_rss_volume_pairing`); both call `coils::kspace::rss_to_kspace`.

- **M4Raw reference coil (ruled, #4749).** The reference is chosen once per item, per slice, as
  the coil of most k-space energy in the input repetition alone, ties to the lowest index
  (`_reference_coils`; `coils::kspace::reference_coils`), and every served tensor of the item
  takes its phase from it. A slice record now equals its group record.
- **M4Raw `dry_iter` file id.** On single-contrast records the owner yields `file_id` "unknown"
  (`m4raw_dataset.py:2615`); reproduced.
- **M4Raw split key.** `record_split_key` (`splits/split_utils.py:74`) keys an M4Raw file on its
  own name (no `sub-` label), so a split keyed on it would put one patient's T1 and FLAIR on different
  sides; the plane index groups by patient id. Not changed here (the split stays with its owner).
- **NIfTI slice of a 4-D file.** `NiftiStrategy.load` (`io_strategies.py:419`) slices
  `(Ellipsis, slice_index)`, the last on-disk axis, which on a 4-D `(X, Y, Z, C)` file is `C`, not
  the depth its comment names; the item is `(Z, X, Y, 1)` of channel `k`. A slice of a 2-D file
  is 1-D and fails in the image constructor. Both reproduced (the second raises).
- **Complex NIfTI.** The strategy's `.to(float_dtype(stored))` drops the imaginary part (torch warns);
  reproduced.
- **Contrast-less file names.** The plane refuses one at construction; the owner at the item.
- **Chain-owned options the owner ignores.** The owners' `UniversalMRIDataset` and
  `M4RawRepetitionDataset` accept `num_virtual_coils`, `kspace_percentile` and `log_scaling`
  (the first also `svd_calibration_lines`) and never read them; both shells refuse a non-default
  value where no chain step applies it (`refuse_inert_chain_options`, one function). M4Raw has
  no SVD mode (its owner refuses `svd`), so any non-default `num_virtual_coils` raises there. A
  config that sets one of them while its step is off builds under the owner and raises under
  the plane.

## Writers (`core/*_writer.rs`, `py/writers*.rs`, `plane/writers/`, not wired)

One row per feature the Python owners offer (`data/writers/`, `data/nifti_export.py`, the write
side of `data/volumes/encodings.py`) and per direct file write elsewhere under `data/`. Status:
**exists** (Rust code serving it is in the library), **to write**, **Python by design** (reason).
Parity: L1 = read back by the original library (and the Rust reader where one exists) gives
bitwise arrays, dtype, shape, affine and the fields the owner sets; L2 = byte-identical file.

Counts: 37 rows; exists 1, written 29, to write 0, Python by design 7.

| # | feature (owner file:line) | status | Rust owner | parity target |
|---|---|---|---|---|
| 1 | `.nii` encoder `python_nifti` (python_encoders.py:24) | written (`write_nifti`) | `core/nifti_writer.rs` (header offsets and datatype codes from `core/nifti.rs`) | L2 for axis-aligned affines; oblique: L2 bar the f32 quaternion (bytes 256..268) |
| 2 | `.nii.gz` encoder `python_nifti_gz`/`native_nifti_gz` (python_encoders.py:32, native_encoders.py:59) | written (`write_nifti(gzip_level=1)`) | `core/nifti_writer.rs` over `gzip_writer::Members` | L1 (libdeflate is not zlib); inflated bytes = row 1 |
| 3 | NIfTI dtypes: nibabel's set (u8 i8 i16 u16 i32 u32 f32 f64 c64 c128); bool, f16 refused; i64/u64 refused without an explicit dtype | written | `core/nifti_writer.rs` | same accept/refuse set |
| 4 | NIfTI geometry: sform from the affine (code 2), qform code 0 with nibabel's quaternion and pixdim from column norms, `set_zooms`, `set_xyzt_units` (service.py:80) | written | `core/nifti_writer.rs` | L1 affine; L2 except quaternion ulps |
| 5 | `encodings.write_nifti` recipe: qform code 1, sform 0, `(X,Y,Z,1,C)` vector intent for C > 1 (encodings.py:117; callers `plane/image.py:136`, `volumes/image.py:248`) | written (`recipe="scanner"`) | `core/nifti_writer.rs` (same builder, other recipe) | L1 |
| 6 | PNG encoder `python_png`/`native_png` (python_encoders.py:38, native_encoders.py:69) | exists (encoder); `write_png` writes the path in place, `atomic=True` publishes | `core/png_writer.rs` | L1 (pixels via Pillow) |
| 7 | PNG grid `python_png_grid`/`native_png_grid` (`make_grid`, `*255+0.5`, clamp) (native_encoders.py:76) | written (`write_image_grid`): grid pixels by the owner's torch `png_io.png_grid_pixels`, not Rust | encode `core/png_writer.rs` | L1 pixels |
| 8 | HDF5 encoder `python_h5`: one contiguous dataset per key (python_encoders.py:53) | written (`write_h5`; dataset paths with intermediate groups and big-endian arrays as h5py writes them, 2026-12-05) | `core/hdf5_writer*.rs`, `core/hdf5_writer_groups.rs` | L1 (h5py + `read_hdf5`; big-endian through h5py only); datatype messages L2 |
| 9 | HDF5 chunked + gzip (+shuffle), complex `{r,i}` compound, bool enum, vlen UTF-8 string attributes (kspace_export.py:71, h5_kspace_layout.py:26) | written (`write_h5(compression="gzip", compression_opts, shuffle, chunks, attrs)`; attrs: `str`, `bytes`, numeric scalars and arrays, little-endian) | `core/hdf5_writer*.rs`, type conventions from `core/hdf5_types.rs` | L1 |
| 10 | `.npy` encoder `python_npy` (python_encoders.py:62) | written (`write_npy`) | `core/npy_writer.rs` (descr table shared with `core/npy.rs`) | L2 |
| 11 | `.npz` deflated `python_npz` (`np.savez_compressed`) (python_encoders.py:70) | written (`write_npz`) | `core/npz_writer.rs` | L1 (zip dates, deflate bytes and sizes differ; members inflate to row 10's bytes) |
| 12 | `.npz` stored (`np.savez`; no owner caller) | written (`compressed=False`) | `core/npz_writer.rs` | L2 bar the zip dates |
| 13 | atomic publish: temp sibling keeping the suffix, fsync, rename, temp removed on failure (safe_io.py:93) | written | `core/publish.rs` | same visible behaviour |
| 14 | `format_for` suffix table (service.py:107) | written | `plane/writers/service.py` (closed table) | same names and errors |
| 15 | `VolumeLayout.AS_GIVEN` (service.py:59) | written | strided gather in `core/strided.rs` | as rows 1, 8, 10 |
| 16 | `VolumeLayout.SLICE_LAST` (array and affine columns permuted) (service.py:67) | written (a transposed view; copied only where the owner's `.npy` header needs C order) | `core/strided.rs` + affine column permutation | L2 `.nii`, `.npy` |
| 17 | `VolumeLayout.CHANNEL_LAST` (a `moveaxis` view, affine kept) (service.py:77) | written | `core/strided.rs` | L2 `.nii`, `.npy` |
| 18 | `WriterService.cast`: `OUTPUT_DTYPES`, round half to even then clip for integers, complex refused (service.py:127) | written (`cast_output`; a NaN bound for an integer raises, naming the file in `OutputWriter`, where the owner writes 0: owner ruling 2026-12-05) | `sample/cast_output.rs`, f16 via `core/half.rs` | bitwise, layout (`order="K"`) included |
| 19 | `write_image` mode check `(dtype, channels)` -> PNG mode (service.py:171) | written | `plane/writers/service.py` | same errors |
| 20 | writer registry names `nifti`, `nifti_gz`, `png`, `png_grid`, `h5`, `npy`, `npz` (registry.py:20) | written | `plane/writers/registry.py`, `encoders.py` (one encoder per format, no backend) | same names |
| 21 | `OutputWriter` channel transform: f64 `x * scale + offset`, then `cast` (output_writer.py:45) | written (`cast_output(scale=, offset=)`, one pass) | `sample/cast_output*.rs` (row 18) | bitwise, layout included |
| 22 | `OutputWriter` frame order restore and frame-axis permutation (output_writer.py:59,70) | written (`plane/writers/output_writer.py`): the permutation is a view; the restore keeps the owner's `np.take` (a copy; dormant, no caller passes `frame_order`) | `core/strided.rs` reads the view | bitwise, `.npy` L2 |
| 23 | `OutputWriter` filename template and extension (output_writer.py:222) | Python by design: `str.format` over config placeholders | — | — |
| 24 | `OutputWriter._to_numpy` (torch -> numpy) (output_writer.py:52) | Python by design: a torch detach at the boundary | — | — |
| 25 | `VolumeAssembler` / `assemble_volume`: slices per `file_id`, gap/repeat refused, each volume written once (volume_assembler.py:19,47) | written (`plane/writers/volume_assembler.py`): `stack_into` places the slices in one `(D, ...)` buffer, the volume is its slice-last view | `kernels/math/stack.rs` | arrays bitwise (strides differ), `.npy` L2 |
| 26 | `KSpaceVolumeExporter`: slices per rung and volume, flush on the next `file_id`, manifest (kspace_export.py:101) | written (`plane/writers/kspace_export.py`): slices stacked straight into complex64/uint8 | rows 9, 25 | L1; manifest equal bar `bytes_on_disk` |
| 27 | `write_kspace_volume` (kspace_export.py:48) | written (`write_h5`, gzip 1, `atomic=True`) | rows 9, 13 | L1 |
| 28 | `read_kspace_volume` (kspace_export.py:81) | written (plane function over `read_hdf5`; reads h5py's files too) | `core/hdf5.rs` | bitwise |
| 29 | `is_kspace_export_dir` and the export manifest JSON (kspace_export.py:96,154) | Python by design: a path test and a JSON text file | — | — |
| 30 | `nifti_export.write_slice_first_nifti` / `write_slice_last_nifti` (nifti_export.py:322,362) | written (`plane/writers/nifti_export.py`, `VoxelGeometry` from the owner) | rows 2, 4, 16 | `.nii` L2 bar the quaternion; `.nii.gz` L1 |
| 31 | `nifti_export` geometry parse and read-back checks (nifti_export.py:215,395-595) | Python by design: XML header parsing and verification, no file write | — | — |
| 32 | `writer_backend_provenance` (service.py:200) | written | plane provenance (encoder settings, formats) | same keys |
| 33 | `resolve_writer_backend` / `require_native` (native_encoders.py:36,41) | Python by design: the selector retires at the switch | — | — |
| 34 | `h5_kspace_layout.rechunk_file` (h5py `w`, `src.copy`) (h5_kspace_layout.py:44) | written (`plane/writers/h5_copy.py`: probes + `read_hdf5` + `write_h5`; group attributes and fixed-length strings refused; unreplaced datasets contiguous) | `core/hdf5_writer*.rs`, `core/hdf5_list.rs` | L1 |
| 35 | `contrast_registration.write_kspace_copy` (h5py `w`) (contrast_registration.py:140) | written (as row 34; `reconstruction_*` dropped and listed in `dropped_kspace_derived_datasets`) | `core/hdf5_writer*.rs`, `core/hdf5_list.rs` | L1 |
| 36 | `regions.mask_cache.write_volume_cache` `np.savez_compressed` with an object array (mask_cache.py:322) | Python by design until the owner stores `qc_keys` as a string array: object arrays need pickle | row 11 for the numeric members | — |
| 37 | `torch.save` stores (`lazy_encode.py:164`, `m4raw_coil_maps.py:204`, `hardware_warp_pose_set_builder.py:203`) and JSON/text writes | Python by design: pickle archives and text; the plane reads `.pt` only | — | — |

### Parity, behaviour and throughput of the written rows

Python surface (`py/writers_files.rs`): `write_npy(path, array)`, `write_npz(path, arrays,
compressed=True)`, `write_nifti(path, array, affine, *, zooms, units, recipe="image"|"scanner",
vector, gzip_level=None, threads=1)`. Arrays of any strides, either byte order, are borrowed as a
`core/strided.rs` view and gathered a chunk at a time; nothing is copied before the encode. Every
writer, `write_png` and `write_gzip` included, takes `atomic=False`: the default writes the given
path in place (create or truncate, fsync), which the owner's `WriterService` relies on because it
hands a temp path it renames itself; `atomic=True` publishes through `core/publish.rs` (hidden
sibling keeping the suffix, fsync, rename, removed on failure, parents created). The plane
`WriterService` (`src/spectramr/data/plane/writers/`) is the one caller passing `atomic=True`, so
each file is renamed once on either path (pinned by
`test_the_native_encoders_write_the_temp_in_place_so_each_file_is_renamed_once`). The borrow
checks the strides' extent in i128 (`strided::extent`, the one `View::new` uses) and against the
memory that owns the array (the owning array up the `base` chain, or the exporter's buffer; where
the chain names no owner, as for a torch tensor's `.numpy()`, the last array on it, whose extent its
creator set), and holds numpy's shared borrow for native byte order; an `as_strided` view reaching
outside raises `ValueError`, over foreign memory too (`test_writers_borrow.py`). A conflicting
rust-numpy borrow is reachable only from another thread while a native `*_into` holds its output
with the GIL released; there is no deterministic hook for it, so it is not tested. `threads` is one parser (`threads_arg`), bounded at
`GZIP_MAX_THREADS` = 64 (2 MiB a thread); a zip member name over 16 bits and an HDF5 rank over 32
raise instead of truncating; a panicking encoder leaves no temp.

| writer | level | what differs from the owner (pinned by) |
|---|---|---|
| npy | L2, every dtype numpy saves, C/F/strided/negative strides/0-d/empty/big-endian; `read_npy` reads every one back, float16 included | object, str, datetime arrays raise `TypeError` where `np.save` pickles or stores them (`test_writers_npy.py`) |
| npz stored | L2 bar the member date | date fixed at 1980-01-01; numpy stamps local time (`test_stored_archive_equals_numpy_savez_but_for_the_dates`) |
| npz deflated | L1 | date as above; deflate bytes and compressed size (zlib-rs, not CPython's zlib 1.3.2); every other record field equal (`test_deflated_records_match_zipfile_but_for_dates_and_sizes`) |
| `.nii` image recipe | L2 for identity, permutation and 90-degree affines, all 10 dtypes, every layout | oblique affines: the f32 quaternion (bytes 256..268) may differ by < 2e-7, the rest is equal; nothing read back uses it under sform code 2 (`test_oblique_affines_differ_at_most_in_the_quaternion`, 40 random rotations) |
| `.nii` scanner recipe | L2 bar the quaternion | as above (`test_scanner_recipe_matches_encodings_write_nifti`) |
| `.nii.gz` | L1 | inflates to the `.nii` bytes; members of `gzip_writer::MIN_BLOCK`, libdeflate level 1 |

Owner behaviour reproduced: nibabel refuses bool and float16 and refuses int64/uint64 without an
explicit dtype; a 0-d array gets pixdim[1:] = 1 (nibabel reads `dim[0] = 0` back as shape `(0,)`
and re-sets the shape on save); `set_zooms` values are written even when they disagree with the
affine; the scanner recipe silently becomes sform code 2 / qform code 0 whenever the f32
quaternion does not read back `np.allclose` to the affine, which includes a plain 90-degree
in-plane turn, not only shears (`encodings.write_nifti` does this today). Refused where nibabel
writes something odd: a temporal unit passed as the spatial one (`units="sec"` gives xyzt 8),
and FreeSurfer's `(N > 32767, 1, 1)` shape hacks.

Throughput, `numpy` input already in memory, owner = `WriterService("python")` (nibabel,
`np.save`, `np.savez_compressed`) through `atomic_publish`, plane = the functions above; median of
7 after a warm-up, one child process per row, two runs (both shown when they differ), i5-1145G7,
load ~1.7, page cache warm, `~/.cache` on NVMe:

| case | owner MiB/s | plane MiB/s | owner peak MiB | plane peak MiB |
|---|---|---|---|---|
| 320x320x32 float32 `.nii` | 245 / 238 | 375 / 385 | 635 | 73 |
| 320x320x32 float32 `.nii.gz` (level 1) | 31 | 98 | 636 | 73 |
| 320x320x32 float32 `.npy` | 941 / 995 | 989 / 1043 | 634 | 73 |
| (16, 320, 320) complex64 `.npy` | 976 / 1011 | 1026 / 1033 | 634 | 86 |
| (16, 320, 320) complex64 `.npz` (deflated) | 30 | 51 | 670 | 86 |
| (16, 320, 320) complex64 `.h5` contiguous (`write_arrays`) | 913 / 957 / 862 | 185 / 966 / 898 | 638 | 87 |
| `write_kspace_volume` (pred, target (16, 320, 320, 1) complex64, mask uint8, gzip 1, 3 attrs) | 21 / 20 / 20 | 58 / 57 / 55 | 672 | 87 |

The two HDF5 rows ran three times (2026-12-05, load 1.5 to 2.7); the plane's first `.h5` run
(185) is an outlier the two repeats and a direct timing (20 ms, as `write_npy`) do not show.
`write_kspace_volume` MiB/s counts one of the two complex volumes; the plane ran one thread.

`WriterService.cast` of the 320x320x32 volume (no file; owner = numpy `WriterService.cast`, plane =
`cast_output`; `copy` = `a.copy()` of the same bytes, the bandwidth floor; `plane 1t` =
`RAYON_NUM_THREADS=1`). Median and range of 5 runs alternating the sides, each the median of 7
calls after a warm-up, 2026-12-05, load 3.8 to 4.4, all under `nice -n 19`:

| case (MiB/s of input) | copy | owner | plane | plane 1t |
|---|---|---|---|---|
| float32 -> int16 | 12553 (8084-17146) | 2167 (615-2281) | 5531 (4200-7446) | 2703 (2277-2873) |
| float64 -> int16 | 12518 (7734-14648) | 906 (735-992) | 12300 (6459-14514) | 4716 (4513-4758) |
| float64 -> uint16 | 10098 (9048-13600) | 910 (681-1033) | 11319 (9089-12298) | 4661 (4468-4812) |
| float32 -> float16 | 12184 (5051-15826) | 1366 (1217-1414) | 9751 (4272-12780) | 6700 (2131-8124) |

The typed path (`sample/cast_output_fast.rs`: one monomorphised loop per (source, target) over
contiguous native-endian aligned input, `multiversion`, `elementwise::CHUNK` pieces over
`scoped_par`, NaN as a per-chunk flag) closed the earlier 3x gap (578 / 464 MiB/s). On one thread
it is 1.25x numpy for float32 -> int16 and 5x for float64 sources (numpy's integer cast runs
`rint`, `clip` and `astype` as three passes); the float64 sources reach the copy bandwidth on all
threads. float32 -> int16 on one thread is still 4.6x below a copy: the saturating `as i32` and the
NaN test are per-lane work a copy does not have. float16 and bool sources, unaligned, strided and
big-endian views keep the element path. Peak RSS owner 642 to 699 MiB (torch import), plane 74 MiB.

`KSpaceVolumeExporter` over one volume of 32 slices, each pred and target (16, 320, 320) complex64
and a (320, 320) mask, two runs (2026-12-05, load 3.9 to 4.9, `nice -n 19`, the median of 2 calls
after a warm-up; MiB/s counts pred's 400 MiB): owner 15 / 12 MiB/s (27.6 / 33.4 s), plane 51 / 43
(7.9 / 9.3 s). Peak RSS above the mark before the first call (input and imports, about 1040 MiB):
owner +1218 MiB, plane +796 MiB, which is the plane's bound: one buffer per stacked array (pred and
target, 400 MiB each; the mask's 3 MiB) plus `threads` gzip chunks; the held slices are the caller's.
The owner holds `np.stack` and `astype(complex64)` copies of each array. Write-side memory of
`VolumeAssembler`: the held slices, one volume buffer, and each channel's cast output, which
`written()` keeps as the owner's does.

Peak RSS is `ru_maxrss` of the child and is dominated by imports: the owner's module imports torch
(about 560 MiB more than the plane's process). The writes themselves were not isolated: the
high-water mark before the first write already holds the float64/complex128 temporaries that built
the input (26 to 52 MiB), so a writer's own peak below that does not show. The one visible case is
the owner's `.npz`, 36 MiB above it (zipfile buffering); the plane's bound is its module docs'
formula (one 1 MiB gather chunk plus the gzip or deflate state). `.npy` is bound by the write and
fsync, so both sides are close. Reproduce with `python native/profile/writers_bench.py --out DIR`.
Not measured: cold cache, the cluster's file systems, gzip
threads > 1.

### HDF5 (rows 8, 9): `write_h5`

`write_h5(path, arrays, *, compression=None, compression_opts=None, shuffle=False, chunks=None,
attrs=None, threads=1)` is h5py's `create_dataset(key, data=a, ...)` per array plus
`f.attrs[k] = str` per attribute. It is hand-written on the reader's definitions: `hdf5_types.rs`
owns both directions of the element types (`elem_of` reads, `type_message` writes),
`hdf5_filters.rs` owns the shuffle both ways, and checksums and filter ids come from
`hdf5-reader`. No second HDF5 library. The file is superblock v2, object headers v2, compact links
in the root group, contiguous or chunked layout (v3, v1 B-tree, every node at libhdf5's full 2K =
64-entry size), shuffle and zlib deflate (libdeflate, levels 0-9), and one global heap for the
string attributes. `chunks=None` with a filter on takes h5py's `guess_chunk` (ported, pinned on
the owners' shapes); `chunks=True` guesses without a filter; a dict gives shapes per key.

| what | level | pinned by (`test_writers_h5.py`, `core/hdf5_*_tests.rs`) |
|---|---|---|
| arrays, every dtype `np.save` takes bar object/str/datetime (float16 included), C/F/strided/reversed/0-d/empty, contiguous or chunked | L1: h5py and `read_hdf5` return them bitwise with their dtype | `test_every_dtype_and_layout_reads_back_as_h5py_writes_it` (14 dtypes x 5 option sets) |
| `str` attributes in number and size (41, one past 64 KiB) | values and `len(attrs)` equal through h5py (the root header carries libhdf5's attribute info message, without which h5py counts none) | `test_many_attributes_and_a_value_past_64_kib_read_back` |
| `guess_chunk` port | equal chunks to h5py on 300 random shapes, item sizes 1 to 16 | `test_guessed_chunks_equal_h5py_over_random_shapes` |
| datatype message per dtype, including the `{r, i}` compound and the bool enum | L2: the bytes h5py's own file holds | the same test (`get_type().encode()`), `every_message_is_the_one_h5py_writes` |
| chunk shape, filter ids, flags and client data, fill time, allocation time, fill value | equal to an h5py-written oracle | `_plists` in the same test |
| `str` attributes | variable-length UTF-8, as h5py writes them; values equal, `''` included | `test_the_kspace_export_volume_matches_the_owner` |
| multi-level chunk B-trees | random single-element and slice reads through libhdf5's B-tree lookup | `test_multi_level_chunk_trees_serve_random_reads` (9100 chunks, 3 levels) |
| the file as a whole | not L2: h5py writes superblock v0 with symbol-table groups and its own allocation order, and zlib's deflate stream | — |

float16, which the owners write to `.h5` and `.npy` (`OUTPUT_DTYPES`), round-trips: the writer
emits h5py's IEEE half type, and `read_hdf5` and `read_npy` now read float16 (both refused it
before).

Served as h5py serves them (2026-12-05; each pinned against an h5py-written oracle in
`test_writers_h5.py`, datatype messages compared with `get_type().encode()`):

- big-endian arrays: the bytes are written as they are under h5py's big-endian type (bit 0 of the
  class bits, in the `{r, i}` members too); h5py reads them back bitwise as `>f4` etc. The native
  reader still reads little-endian only, so these round-trip through h5py, not `read_hdf5`.
- dataset names with `/`: intermediate groups are created (`core/hdf5_writer_groups.rs`), a
  leading `/` is the root and repeated slashes are one; h5py's refusals and exception types are
  reproduced: a trailing slash and an existing name (`ValueError`), a path through a dataset
  (`TypeError`). A `.` or `..` component is refused by name (h5py gives a confusing
  "name already exists").
- attributes: `str` as variable-length UTF-8 (`np.str_` raises `TypeError` as in h5py), `bytes`
  as variable-length ASCII, anything else through `numpy.asarray` as a numeric (bool, int, uint,
  float, complex) scalar or array attribute. A big-endian attribute stays refused: h5py writes
  it, but the native reader refuses a whole file carrying one (`hdf5_source.rs::attr_value`). `None`, objects, unicode arrays
  and Python ints past int64 raise h5py's `TypeError` messages. Attribute names were never
  path-parsed (h5py stores `a/b` as a name), and the writer never refused them.

Still refused, each naming itself, where the owner writes: compression other than gzip,
fixed-length byte-string (`S`), void and datetime attributes, and an attribute message past
64 KiB (libhdf5 moves those to dense storage, which this writer does not write). Rows 34 and 35
(`plane/writers/h5_copy.py`) copy a source file through the probes and `write_h5` (`strings=`,
`dataset_attrs=`, `filtered=`); they refuse group attributes and fixed-length strings, store
every unreplaced dataset contiguous and write a variable-length string ASCII
(`tests/unit/data/plane/writers/test_h5_copy.py`).

## PlaneSpec (`plan/`, `plan/canonical_json.rs`, `py/plane_spec.rs`, not wired)

`plane_table()` lists what the plane serves as `{area: {kind: {status, options, reason}}}`, status
`served`, `python_step`, `planned` or `refused` (a planned or refused row carries its reason).
Each area is read from the registry that already decides it; nothing is listed twice:

| Area | Read from |
|---|---|
| `collate` | `collate::STRATEGIES` |
| `dataset` | `datasets/sources.rs` `listing()` (the `SOURCES` kinds, then the old-name `ALIASES`) |
| `degrade` | `degrade/table.rs` (`listing()`, kind `<source>/<axis>`; `lookup()` shares its reason text) |
| `head` | `datasets/heads.rs`: the stages each `sources!` row declares at the head of its items, and the `head.<Stage>.<option>` options an arm may give them |
| `mask` | `masks/family.rs` `GEOMETRIES` (the binding's `match` now reads it) |
| `rule` | `plan/rules.rs` (a rule's options are the values Rust serves), from the name tables its parse sites read (`INTERLEAVED_DTYPE`, `RealInput`, `Pairing`, `Magnitude`, `ZeroStd`, `PatchDims`, `MASK_SEED`, `CastNan`); Python's `plane_spec/rules.py` holds the owner values and every shell that hands one to Rust reads it there |
| `stage` | `transforms/stage_kinds.rs`: `STAGES` (the names `py/classes/stage_args*` dispatch on, with the option lists a spec's declared options and `plane_project_check` are held to), `ALIASES` (the 9 registry names, each served by its class's row, no options of their own), `TREES` (`Compose`, `OneOf`, `TracedCompose`) and `PYTHON_STEPS` (4 rows, status `python_step`) |
| `writer` | `core/publish.rs` `FORMATS` (the plane `WriterService` registry refuses any other format); the `OUTPUT_FORMATS` rows a spec's writer (`data.modes.infer.output`) may name list `OUTPUT_OPTIONS`, the `ModeOutputSchema` fields bar `format`, and the encoder-only rows list none |

Counts, printed by this script over `spectramr_io.plane_table()` (2026-12-14, release/0.1):

```python
import collections, spectramr_io as n
for area, rows in sorted(n.plane_table().items()):
    c = collections.Counter(r["status"] for r in rows.values())
    opts = "listed" if all(r["options"] is not None for r in rows.values()) else "not yet listed"
    print(f"| `{area}` | {len(rows)} | " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) + f" | {opts} |")
```

| Area | Rows | By status | Options |
|---|---|---|---|
| `collate` | 7 | served 7 | not yet listed |
| `dataset` | 29 | served 29 | listed |
| `degrade` | 92 | refused 5, served 87 | listed |
| `head` | 42 | served 42 | listed |
| `mask` | 13 | served 13 | not yet listed |
| `rule` | 8 | served 8 | listed |
| `stage` | 114 | python_step 4, served 110 | not yet listed |
| `writer` | 7 | served 7 | listed |

Not yet listed: readers (separate functions, no name table), the patch route
(`patches.plan.source` and `slice_source` are decided in Python's `patch_plan.py`; no Rust code
reads them), and the options of `collate` and `mask` rows, of the stock stages
and of the `python_step` rows (read by name at run time through `Params` and `Options`, or as Python
attributes in `stage_args*`).
A spec naming an unlisted area or option is refused.

`plane_spec_check(bytes)` accepts only the canonical text Python's `canonical.dumps` writes (a
strict parser, no re-serialisation: whitespace, unsorted or duplicate keys, a non-`ensure_ascii`
escape or a float that is not Python's `repr` is refused; at most 4 MiB), version 1, exactly the
keys of the sections Rust reads (datasets, chain, collate, rules, writers; the loader, patches,
precision and seeds sections are Python owner records and need only be objects), then returns
blake2b-256 of the bytes once every kind, option and rule id is served. One walk collects the
items; `plane_spec_digest(bytes)` stops after it, so `PlaneSpec.from_bytes` decodes a spec Rust
does not yet serve. A refusal raises
`PlaneRefused(area, kind, option, reason)`. Python's `validate_plane_spec` calls the Rust check;
there is no second decision.

## Duplicates removed at the switch

`SeqPhilox` (`kernels/philox.rs`, with its device twin in `masks/poisson.cu`) is not one of them: the owner
ruled (2026-12-15) it is permanent.

Each item below exists twice today, once in the path that runs and once in the plane. The owner
ruled (2026-12-04) that each goes when production switches to the plane, not before:

- **Precision plan.** `src/spectramr/data/precision.py` and `sample/precision.rs` with
  `py/precision.rs` both decide the held and computed dtypes.
- **Seed derivation.** `spectramr.core.seeding._hash` and `rng/seed.rs::derive_seed` both derive
  stream seeds; `rng/seed_golden_tests.rs` keeps them byte-identical until one goes.
- **Writer write paths.** `data/plane/writers/` keeps its own write path beside `data/writers/`:
  `WriterService` (`write_volume`, `write_arrays`, `write_image`, `write_image_grid`), the `WRITER`
  instance, `_slice_last` (a view, where the owner copies to C order) with `_ARRANGE` bound to it,
  `_VOLUME_PAYLOADS`, `OutputWriter` (`__init__`, `_resolve_filename`,
  `_extension_for_format`), `VolumeAssembler` (`__init__`, `add`, `discard`, `file_ids`, `volume`,
  `written`) and `KSpaceVolumeExporter` (`__init__`, `finish`). The tables, `VolumeLayout`,
  `format_for`, `_array_payload`, `_require`, the encoder settings and the k-space export names
  are imported from `data/writers/` until then, so both paths share one object of each.

## Intel MKL (`mkl` cargo feature, opt-in, off by default)

Owner decisions of 2026-12-08: MKL is an opt-in build with its own digest set; the default wheel
and every digest pinned today are unchanged. Slice 1 routes one kernel through it: each
2048-column leaf of the coil Gram (`linalg::gram::gram_threads`, so noise covariance, compression
and ESPIRiT) is one float64 `cblas_zherk` (never `cherk`). Leaves and their reduction order are
the hand-written path's, so the result is still independent of the thread count; it differs from
the hand-written Gram by the summation order inside a leaf (worst measured relative error in the
PR, bound `4e-15` in `kernels/mkl/tests.rs`).

```bash
module load intel-oneapi/2025.1.0          # MKLROOT; without it the feature is a build error
cd native && maturin build --release --features mkl --out target/wheels
```

- **Loading.** `build.rs` bakes `$MKLROOT/lib/libmkl_rt.so.2` into the crate (and an rpath); the
  library is opened at run time with `RTLD_LOCAL`, so it neither interposes on nor is interposed
  by the MKL linked into torch. `SPECTRAMR_MKL_RT` overrides the path (also the test seam). When
  it cannot be opened, lacks a symbol or refuses a pin, every MKL kernel raises
  `spectramr_io.NativeMklUnavailable` (a `RuntimeError`, `core::error::Error::MklUnavailable`);
  nothing falls back to the hand-written code.
- **Pins at init, in order:** LP64 interface; the sequential threading layer (no MKL threads, no
  second OpenMP runtime; parallelism stays in `scoped_par`); `MKL_CBWR_Set(MKL_CBWR_AVX2)`, then
  `MKL_CBWR_Get` must read back AVX2. An `MKL_CBWR` environment variable cannot move it.
- **Provenance:** `spectramr_io.mkl_provenance()` returns `{"feature": False}` in the default
  build, else `feature`, `library`, `version`, `interface_layer`, `threading_layer`, `cbwr` (read
  back), `gram`, `espirit_calibration_eigh` and `mix`. The profiling harness (`native_mkl`) and
  `nv_read.py` stamp it.
- **Held:** VML log scaling (`kernels/norm/map.rs`) stays scalar. The hand-written Gram leaf,
  calibration eigh and mixing tiles stay the default build's (and the `*_native` reference twins of
  the mkl build) and are deleted only after the owner re-pins the MKL digests.

Slice 2 adds two kernels.

- **ESPIRiT calibration eigh** (`coils::espirit`, `k^2 C` square, 576 at 16 coils and kernel 6):
  one float64 `LAPACKE_zheevd` (`kernels/mkl/eigh.rs`). ESPIRiT reads the kept vectors only
  through their projector, so LAPACK's eigenvector phase does not reach the maps. The per-pixel
  `C x C` eigh stays hand-written (MKL is 0.35x at 4 x 4 in the spike).
- **Coil mixing** (`linalg::mix::mix_threads`, so whitening, compression, operator simulation and
  M4Raw registration): one sequential `cgemm` (`zgemm` for float64) per slice and fixed
  4096-column block. Complex data is multiplied in place; the interleaved real layout is packed per
  block. The blocks do not move with the thread count, and `kernels/mkl/tests_mix.rs` pins one
  bitwise result across 1-8 threads, both layouts and every 8-byte offset of input and output
  (MKL's non-strict CBWR does not promise alignment independence, so this is measured, not given).

Tolerances against the hand-written kernels (`kernels/mkl/tests_eigh.rs`, `tests_mix.rs`,
`coils/tests_espirit.rs`; measured on gen9 and gen10, identical):

| quantity | measured | bound |
|---|---|---|
| eigh, `max abs(dlambda) / max abs(lambda)` | 3.2e-15 (576), 9.1e-16 (144) | 5e-15 |
| eigh, `1 - abs(<v, v_mkl>)`, leading vector | 1.1e-15 | 4e-15 |
| eigh, projector on the leading 40 | 7.8e-16 (576), 1.6e-15 (144) | 4e-15 |
| ESPIRiT maps (complex64), `max abs(diff)` | 0 (test), 2.3e-10 (bench, 256^2) | 1e-6 |
| mix complex64, `max abs(diff) / max abs(y)` | 1.2e-7 to 2.4e-7 | 6e-7 |
| mix complex128, same | 1.6e-16 | 4e-16 |

Speed (same process, same input, hand-written twin vs MKL, median of 9 after 2 warm-ups,
non-exclusive nodes; gen10 = Xeon Gold 6148, gen9 = E5-2680 v4):

| kernel | threads | gen10 ms (x) | gen9 ms (x) |
|---|---|---|---|
| eigh 576 (Wishart) | 1 | 860 -> 102 (8.4x) | 1412 -> 143 (9.9x) |
| eigh 144 (Wishart) | 1 | 11.5 -> 2.5 (4.5x) | 18.0 -> 3.7 (4.8x) |
| ESPIRiT 16 x 256^2, ACS 32, k 6 | 1 | 2891 -> 1983 (1.46x) | 3832 -> 2509 (1.53x) |
| ESPIRiT 16 x 256^2, ACS 32, k 6 | 8 | 1330 -> 425 (3.1x) | 1835 -> 512 (3.6x) |
| ESPIRiT 4 x 256^2, ACS 24, k 6 | 1 | 108 -> 95 (1.14x) | 140 -> 120 (1.17x) |
| mix 16 x 16 by 16 x 102400 | 1 | 6.0 -> 3.0 (2.0x) | 8.8 -> 5.1 (1.7x) |
| mix 16 x 16 by 16 x 102400 | 8 | 1.03 -> 0.72 (1.4x) | 2.42 -> 1.06 (2.3x) |
| mix 15 x 15 by 15 x 235520 | 1 | 14.3 -> 6.8 (2.1x) | 22.4 -> 10.6 (2.1x) |
| mix 4 x 4 by 4 x 65536 | 1 | 0.52 -> 0.40 (1.3x) | 0.54 -> 0.44 (1.2x) |
| mix 4 x 4 by 4 x 65536 | 8 | 0.24 -> 0.28 (0.86x) | 0.27 -> 0.31 (0.87x) |
| mix 16 x 16, interleaved real | 1 | 7.6 -> 5.9 (1.3x) | 12.5 -> 8.4 (1.5x) |

The ESPIRiT numbers include slice 1's `zherk` Gram on both sides of the MKL column. After the
calibration eigh, the single-thread ESPIRiT time is the per-pixel `16 x 16` eigh and the
correlation transform, which this slice leaves hand-written. Not measured: the end-to-end
transforms through Python, P100/V100 GPU nodes (the kernels are CPU-only), and the 4 x 4 mix at 8
threads, which is slower on MKL and is not routed around (one owner per kernel).

## GPU: the NUFFT behind the `cuda` feature

`--features cuda` adds the gridding NUFFT on the device (`kernels/nufft/cuda/`). It builds with no
CUDA toolkit: the driver is opened at run time through `cudarc`, the kernels are compiled by NVRTC for
the device found at first use (`sm_60` and `sm_70` measured), and it runs on torch's stream and
buffers. cuFFT and NVRTC are opened only from the absolute paths given to `nufft2d_cuda_init` (torch's
own copies); every other CUDA call raises until it has run, so the process never holds two cuFFTs.
`tests/test_nufft_cuda.py` runs on a GPU node (V100 and P100) and skips elsewhere.

Numbers from a laptop are relative (AVX-512 + a T500 here). `scripts/profiling/submit_profile_array.sh`
is a different tool: it runs `spectramr profile` (Scalene, end to end, one arm per array task), so it
does not run these scenarios. The two are complementary -- Scalene finds *which* host code is hot in a
real run, these scenarios compare *back ends* for one operation. Running `make -C native profile` on a
cluster node would need a Rust toolchain there (not tried) and `sbatch --wrap --gpus 1`.
