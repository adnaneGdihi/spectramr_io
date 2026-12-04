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
or `native_philox`. Selecting `native_philox` without the extension raises. The one seam is
`variable_density_poisson_disc`, so the radius bisection and `_draw_poisson` both follow it. The
native path draws one 63-bit seed from the caller's torch generator and calls `poisson_disc` with
batch 1; the trim and top-up stay in torch. Train and infer provenance stamp the backend, its RNG and
`equivalence_to_python: distribution-only`. DataLoader workers set `RAYON_NUM_THREADS=1`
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

## GPU (not built yet)

The `cuda` cargo feature is off. When a profile shows a host-side step that belongs on the device,
compile for `sm_60` (P100), `sm_70` (V100), `sm_75` (local T500), `sm_89` (Ada) plus PTX, and share
torch's stream and allocator; otherwise prefer `torch.compile`/Triton. Nothing needs `nvcc` today.

Numbers from a laptop are relative (AVX-512 + a T500 here). `scripts/profiling/submit_profile_array.sh`
is a different tool: it runs `spectramr profile` (Scalene, end to end, one arm per array task), so it
does not run these scenarios. The two are complementary -- Scalene finds *which* host code is hot in a
real run, these scenarios compare *back ends* for one operation. Running `make -C native profile` on a
cluster node would need a Rust toolchain there (not tried) and `sbatch --wrap --gpus 1`.
