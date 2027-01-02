# Numerical kernels

Random streams, FFT, NUFFT and Toeplitz, selection, convolution and resampling.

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
`out + threads × (tile + rustfft scratch)`. The tile is about 32 KiB, and at least 8 columns of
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

### Three dimensions (`python/spectramr_io/nufft_3d.py`)

`nufft3d_forward(traj, images)` and `nufft3d_adjoint(traj, samples, size, weights=None)` are the same
sums on `(..., D, H, W)` volumes, with `traj` float32 `(3, M)` and the window and `2N` grid above. They
are the `nufft:forward3d` and `nufft:adjoint3d` rows of `coverage.TENSOR_OPS`. The FFT, the gather and
the scatter are torch's on both devices. Each call builds the points; an iteration keeps
`trajectory_points(traj, size)` and calls its `forward` and `adjoint`. On the CPU the scatter of the
adjoint takes one thread; on CUDA its last bits change from call to call, unless torch is set to
deterministic algorithms.

`profile/bench_nufft_3d.py`, radial spokes, ms per call without the set-up, this / `torchkbnufft`. The
CPU is a shared Xeon E5-2680 v4 node, the GPU a P100:

| device | image, samples, coils | forward | adjoint |
|---|---|---|---|
| CPU, 1 thread | 64³, 262,144, 1 | 544 / 5733 | 1133 / 6732 |
| CPU, 4 threads | 64³, 262,144, 1 | 207 / 2672 | 1106 / 2233 |
| CPU, 4 threads | 64³, 262,144, 8 | 670 / 5401 | 2692 / 4500 |
| CUDA | 64³, 262,144, 1 | 34.0 / 86.9 | 11.3 / 164.5 |
| CUDA | 64³, 262,144, 8 | 43.2 / 166.3 | 64.7 / 213.0 |
| CUDA | 128³, 2,097,152, 8 | 345 / 1375 | 522 / 1707 |

The relative error against the dense float64 sum is at most 1.2e-5 here, and 8.5e-4 to 9.4e-4 for
`torchkbnufft`. The last row peaks at 4.2 GiB (forward) and 5.4 GiB (adjoint) above its inputs.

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
