# MKL and CUDA backends

The opt-in `mkl` feature and the `cuda` feature.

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
maturin build --release --features mkl --out target/wheels
```

- **Loading.** `build.rs` bakes `$MKLROOT/lib/libmkl_rt.so.2` into the crate (and an rpath); the
  library is opened at run time with `RTLD_LOCAL`, so it neither interposes on nor is interposed
  by the MKL linked into torch. `SPECTRAMR_MKL_RT` overrides the path (also the test seam). When
  it cannot be opened, lacks a symbol or refuses a pin, every MKL kernel raises
  `spectramr_io.NativeMklUnavailable` (a `RuntimeError`, `core::error::Error::MklUnavailable`);
  nothing falls back to the hand-written code.
- **Pins at init, in order:** LP64 interface; the sequential threading layer (no MKL threads, no
  second OpenMP runtime; parallelism stays in `scoped_par`); `MKL_CBWR_Set(MKL_CBWR_AVX2)`, then
  `MKL_CBWR_Get` must read back AVX2. An `MKL_CBWR` environment variable cannot move it;
  `SPECTRAMR_IO_MKL_CBWR=fastest` (or `set_backend`) asks for `AUTO`, and only then does an AVX-512
  node read the AVX-512 rows of the FFT routing table (`kernels/fft/route.rs`).
- **Provenance:** `spectramr_io.mkl_provenance()` returns `{"feature": False}` in the default
  build, else `feature`, `library`, `version`, `interface_layer`, `threading_layer`, `cbwr` (read
  back), `gram`, `espirit_calibration_eigh` and `mix`. The profiling harness (`native_mkl`) and
  `nv_read.py` stamp it.
- **Held:** VML log scaling (`kernels/norm/map.rs`) stays scalar. The hand-written Gram leaf,
  calibration eigh and mixing tiles stay the default build's (and the `*_native` reference twins of
  the mkl build) and are deleted only after the owner re-pins the MKL digests.

Slice 2 adds two kernels.

- **ESPIRiT calibration eigh** (`coils::espirit`, `k^2 C` square, 576 at 16 coils and kernel 6):
  one float64 `LAPACKE_zheevr` (`kernels/mkl/eigh.rs`). ESPIRiT reads the kept vectors only
  through their projector, so LAPACK's eigenvector phase does not reach the maps. The per-pixel
  `C x C` eigh takes `zheevr`'s top pair from 16 coils on (`coils::espirit_pixel`) and stays
  hand-written below (MKL is 0.35x at 4 x 4 in the spike).
- **Coil mixing** (`linalg::mix::mix_threads`, so whitening, compression, operator simulation and
  M4Raw registration): one sequential `cgemm` (`zgemm` for float64) per slice and fixed
  4096-column block. Complex data is multiplied in place; the interleaved real layout is packed per
  block. The blocks do not move with the thread count, and `kernels/mkl/tests_mix.rs` pins one
  bitwise result across 1-8 threads, both layouts and every 8-byte offset of input and output
  (MKL's non-strict CBWR does not promise alignment independence, so this is measured, not given).

A centred FFT spreads its planes over the threads; one plane is one DFTI call on one thread, so a
single large plane gains nothing from more threads.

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

## GPU: the `cuda` feature, built into every shipped wheel

Every release and dev wheel is built with `cuda` (`[tool.maturin] features` in `pyproject.toml`); a wheel
without it is a defect. `spectramr_io.compiled_features()` lists the features of the loaded wheel, and
`ci/check_wheel.sh` asserts them, the absence of build-time CUDA links and the GPU-less import.

`--features cuda` adds the gridding NUFFT on the device (`kernels/nufft/cuda/`). It builds with no
CUDA toolkit: the driver is opened at run time through `cudarc`, the kernels are compiled by NVRTC for
the device found at first use (`sm_60` and `sm_70` measured), and it runs on torch's stream and
buffers. cuFFT and NVRTC are opened only from the absolute paths given to `nufft2d_cuda_init` (torch's
own copies); every other CUDA call raises until it has run, so the process never holds two cuFFTs.
`tests/test_nufft_cuda.py` runs on a GPU node (V100 and P100) and skips elsewhere.

### A plane chain on the device

`gpu_chain.run_chain(chain, batch, key=PlaneKey(root, pass_index, samples))` runs a plane `Compose` tree on a
collated batch: `data` on the device, `affine`, `type`, `file_id` and `slice_index` on the host
(`chain_input(moved, host)` puts them back after `to_device`). Gates, `OneOf` choices and stage draws come from
the host chain's streams, so an item draws the same on either side; the outputs agree within each stage's
device bound. A draw sees shapes, image types and affines only (`transforms/stage/planned.rs`). A gate that
splits the batch runs the stage on the items it passed, and raises when they come out with another shape or
dtype. `StampAcquiredExtent` and `EnsureSpatialConsistency` update the host metadata without a device call.
The applied-transforms history is not kept.

A stage that changes the grid (`Crop`, `Pad`, `CropOrPad`, `Resample`, `Resize`, `KSpaceTruncation`, the ULF
renders) gives the new affine from the old one on the host (`Stage::publish`), so the next stage reads it there.
A warp's call takes each image's affine, and a label map's own interpolation and padding. The host warps compute
in float32, so a label or integer image is lifted to float32 for the call. `Crop` and `Pad` make one call per grid
when an item's images differ in shape. Beside image dicts, a bare tensor is no image, whatever its rank
(`device::is_image`). Still refused by name: a `mean` or `median` pad, a second grid in
`_EnsureMinimumSpatialSize` or `SelectMiddleSlice`, float64 images in a warp, B-spline image interpolation in
the elastic and anisotropy stages, anisotropy on images of two grids, and lesions with a `brain_mask`,
`acquisition_params` or `tissue_params`.

Images over one buffer (`input` and `target` of a same-repetition arm) run once where the stage treats them
alike, and share the output (`transforms/stage/sharing.rs`). They must have one shape and, on every item, one
type and affine; a per-image stage must also hold equal draws and equal values for them, so two images with
their own noise level or seed each get a call. An image with entries of its own (`<image>.mask`) never shares.
No device stage writes into its input. A stage that acts on every image of a grid takes the entries with a
`type`, as the host does; in a batch of bare tensors it takes them all.

Each CUDA stream has its own status record. `gpu.check()` reads those of every stream and clears each on its
own stream, so a check on the training stream cannot erase what the prefetch stream reports meanwhile.
`gpu.take(device)` moves the current stream's record out and leaves it clear. A feed that takes it after each
batch can check a batch when it hands it over, and a prefetched batch's error waits for that batch.

A batch whose items stop matching (a gate passed some and the stage changed their shape) raises
`UnevenBatchError`, and a stage or Python step that cannot take an item raises `NotImplementedError`. The
first is also the second, so a caller catches `NotImplementedError` to run that batch on its host chain.

A source applies its coil head (`CoilCombineTransform`) to every item it serves.
`_native.dataset_defer_coil_head(index)` returns `(index, stage, options)`: an index whose items keep every
coil, and the stage to run first in the chain, which gives the items the first index serves. It returns `None`
when the head changes nothing, and raises `NotImplementedError` when something reads the combined item: a head
or a volume check that runs after it (M4Raw triplets, Cartesian BART), or a coil-map store checked against the
k-space. The raw items are larger than the combined ones by the coil count, except for `flatten`.
`chain_input` keeps the entries whose name starts with `_` on the host: they are what the head reads
(`_coil_split`).

A Python step whose class defines `_plane_keeps(self, images)` is asked, per item, whether it leaves the item
unchanged; `images` maps a name to `((C, X, Y, Z), affine)`. It is skipped when all say yes and refused when
one says no. A stage that leaves an image's affine on the device ends the chain with an error, except
`CropOrPad`, whose affines are computed on the host.

A transform with `apply_device_batch(batch, source)` computes in torch on the batch itself: the stages on
whole volumes (`Deface`, `RegisterToReference`, ...), `NormalizeTransform`, `DigitalTwinDegradation`, which
gives the device call each item's voxel size, and `_ResampleToReferenceTransform`, which runs `Resample`. It
runs between the planned stages on the items its gate, or the `OneOf` around it, let through
(`subjects/batch_steps.py`). `source` holds the host values of the stamps the batch still has as they were
copied, so the step reads them without waiting for the device; other stamps it reads from the device. With a
`keep` the step is refused by name. A subclass that overrides `apply_transform` alone does not inherit it.

`PhaseShiftTransform`, `TemporalFlipTransform` and `FrameDropoutTransform` turn their draws into a table of
source frames on the host, which is also what the host stage copies by, and the device gathers by it
(`FrameGather`, any dtype). `RandomMotionBlur` takes the key of its instance's direction.

These steps are refused by name before any work is enqueued: every other Python step (`Lambda`, a callable
`masking_method`, a `keep`, and the stages that read files: `BundleMultiEcho`, `ForegroundMaskExtractor`,
`LoadAcquisitionMetadata`, `LoadDWIMetadata`). A `Compose` subclass with its own Python `apply_transform`
(`TracedCompose`) is one of them: pass `Compose(chain.transforms)`. An image dtype a stage does not take on the
device (a `uint8` label under `Flip`) raises by name when the chain reaches that stage.

`DevicePrefetcher(..., on_device=f)` calls `f(moved, host)` on its side stream after each copy, which is where
a loader runs the chain ahead of the training step. With `background=True` the source, the copy and `f` run on a
thread of their own, so the training thread waits only when no batch is ready.

Every process compiles the kernel modules it uses. `spectramr_io.gpu.set_kernel_cache(directory)`
keeps them on disk, so a later process reads them instead; it is off by default. Files are named by a
SHA-256 of the kernel source, the NVRTC build, its flags and the GPU architecture, and hold a SHA-256
of their own content: an edited kernel gets a new file and a damaged one is compiled again. The files
are code the GPU runs, so keep the directory writable only by accounts you trust.
`gpu.provenance()["kernel_cache"]` reports the directory and how many modules were read and compiled.

`src/backend/cuda/cubins.txt` holds the SHA-256 of every compiled module for `sm_60` and `sm_70`, one row
per line and NVRTC build. `cargo test --features cuda --lib every_module_compiles` compiles them without a
GPU and fails when one changed, naming it, so a refactor of a `.cu` file shows that it left the GPU code
alone. Comments and blank lines do not move a cubin; a constant does. After an intended change, or a merge
conflict in the file, record it with `SPECTRAMR_BLESS=1 cargo test --profile gate --features cuda --lib
every_module_compiles`: only the rows of the NVRTC build in use are replaced. A build without rows fails.
The rows are those of `nvidia-cuda-nvrtc-cu12` 12.6.85, the one torch's cu126 wheel installs;
GitHub CI takes that wheel and runs this test.

Numbers from a laptop are relative (AVX-512 + a T500 here). `scripts/profiling/submit_profile_array.sh`
is a different tool: it runs `spectramr profile` (Scalene, end to end, one arm per array task), so it
does not run these scenarios. The two are complementary -- Scalene finds *which* host code is hot in a
real run, these scenarios compare *back ends* for one operation. Running `make profile` on a
cluster node would need a Rust toolchain there (not tried) and `sbatch --wrap --gpus 1`.
