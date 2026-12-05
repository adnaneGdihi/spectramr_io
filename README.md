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

`fft2c`/`ifft2c`/`fft2c_into`/`ifft2c_into` follow `fft_ops.fft2c`; `fftc_into` and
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

## Selection, Gaussian and resampling kernels (`kernels/{select,conv,interp}`, not wired)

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
- `quantile_torch`: `min(n, 2^24)` elements of scratch.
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
pass_index=pass)`, so a pass is bitwise the same at 1 and 4 threads (tested). Bitwise against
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

## Duplicates removed at the switch

Each item below exists twice today, once in the path that runs and once in the plane. The owner
ruled (2026-12-04) that each goes when production switches to the plane, not before:

- **Poisson-disc draws.** `core/philox.rs` (`Philox`, used by `core/poisson*`) duplicates the
  Philox stream of `rng/stream.rs` and `rng/draw.rs`. The masks move to `rng::Stream` at the switch.
- **Precision plan.** `src/spectramr/data/precision.py` and `sample/precision.rs` with
  `py/precision.rs` both decide the held and computed dtypes.
- **Seed derivation.** `spectramr.core.seeding._hash` and `rng/seed.rs::derive_seed` both derive
  stream seeds; `rng/seed_golden_tests.rs` keeps them byte-identical until one goes.

## GPU (not built yet)

The `cuda` cargo feature is off. When a profile shows a host-side step that belongs on the device,
compile for `sm_60` (P100), `sm_70` (V100), `sm_75` (local T500), `sm_89` (Ada) plus PTX, and share
torch's stream and allocator; otherwise prefer `torch.compile`/Triton. Nothing needs `nvcc` today.

Numbers from a laptop are relative (AVX-512 + a T500 here). `scripts/profiling/submit_profile_array.sh`
is a different tool: it runs `spectramr profile` (Scalene, end to end, one arm per array task), so it
does not run these scenarios. The two are complementary -- Scalene finds *which* host code is hot in a
real run, these scenarios compare *back ends* for one operation. Running `make -C native profile` on a
cluster node would need a Rust toolchain there (not tried) and `sbatch --wrap --gpus 1`.
