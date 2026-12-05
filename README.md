# native/ — Rust data-plane kernels (`spectramr_native`)

Torch stays the numeric core. This project is for the **host side**: loader manipulations that
yield batches, and the artifact/snapshot/log writers. Nothing here sits inside the autograd graph.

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

Layout: `crates/spectramr_native/` (abi3-py312) · `profile/` (scenarios + `_harness.py`, results in
gitignored `profile/results/`) · `tests/` · `Makefile`. The library has two layers:

- `src/core/`: pure Rust, no PyO3 or numpy types (`cargo test --no-default-features` builds and
  tests it alone). Every reader (NIfTI, DICOM, HDF5, npy/npz, PNG, MetaImage, NRRD) implements `reader::Reader`
  (`open(path, &Selector)`, `layout`, `attrs`, `read_into(&mut [u8])`) over the one
  `select::Selector` (a NumPy basic index plus a member key); byte swap and scaling live in
  `convert.rs`, the strided copy of a selection in `select.rs`.
- `src/py/` (cargo feature `python`, on by default): the PyO3 layer. `read.rs` converts the
  selector, releases the GIL, maps `core::error::Error` to the Python exception and turns `Attrs`
  into a dict for every reader; each `read_*` function is a shim over it.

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

## Poisson-disc rep masks (wired behind a setting, default Python)

`poisson_masks[_into]` ports the per-item draw `_draw_poisson` (`data/transforms/rep_mask_patterns.py`),
and `poisson_disc[_into]` ports its core, `variable_density_poisson_disc`. Each call draws one batch,
runs scoped threads across the samples and writes one `(B, H, W)` bool buffer. Sample `b` uses Philox4x32-10
keyed by `(seed, first_index + b)`, so the output does not depend on the thread count. A batch of
one runs inline and never fixes the thread count. The contract and the points where this port differs
from Python are listed in `src/core/poisson.rs`.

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

## Reader cache (`data.caching.strategy: ram`, default off)

`core/read_cache.rs` keeps, per process, up to `ram_budget_mb` of decoded compressed blocks: filtered
HDF5 chunks a selection uses partly, and whole inflated `.nii.gz` streams. Keys are the file's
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
peak above the value after `import numpy` and `spectramr_native`.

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

## GPU (not built yet)

The `cuda` cargo feature is off. When a profile shows a host-side step that belongs on the device,
compile for `sm_60` (P100), `sm_70` (V100), `sm_75` (local T500), `sm_89` (Ada) plus PTX, and share
torch's stream and allocator; otherwise prefer `torch.compile`/Triton. Nothing needs `nvcc` today.

Numbers from a laptop are relative (AVX-512 + a T500 here). `scripts/profiling/submit_profile_array.sh`
is a different tool: it runs `spectramr profile` (Scalene, end to end, one arm per array task), so it
does not run these scenarios. The two are complementary -- Scalene finds *which* host code is hot in a
real run, these scenarios compare *back ends* for one operation. Running `make -C native profile` on a
cluster node would need a Rust toolchain there (not tried) and `sbatch --wrap --gpus 1`.
