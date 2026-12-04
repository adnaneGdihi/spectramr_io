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
  tests it alone). Every reader (NIfTI, DICOM, HDF5, npy/npz, PNG) implements `reader::Reader`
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

## GPU (not built yet)

The `cuda` cargo feature is off. When a profile shows a host-side step that belongs on the device,
compile for `sm_60` (P100), `sm_70` (V100), `sm_75` (local T500), `sm_89` (Ada) plus PTX, and share
torch's stream and allocator; otherwise prefer `torch.compile`/Triton. Nothing needs `nvcc` today.

Numbers from a laptop are relative (AVX-512 + a T500 here). `scripts/profiling/submit_profile_array.sh`
is a different tool: it runs `spectramr profile` (Scalene, end to end, one arm per array task), so it
does not run these scenarios. The two are complementary -- Scalene finds *which* host code is hot in a
real run, these scenarios compare *back ends* for one operation. Running `make -C native profile` on a
cluster node would need a Rust toolchain there (not tried) and `sbatch --wrap --gpus 1`.
