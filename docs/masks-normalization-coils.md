# Masks, normalization and coils

k-space mask families, intensity normalization and the coil kernels.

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

`poisson_masks[_into]` ports the per-item draw `_draw_poisson` (`data/transforms/rep_mask_patterns.py`),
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
| 4 | `radial`, `golden_angle` | `traj::radial`, `traj::golden_radial_ordering`, `rank::Ladder` | ladder and raster bitwise given the owner's bins; native bins agree on >= 99.5 % (libm against SLEEF `cos`/`sin`) |
| 5 | `variable_density` | `Family::VariableDensity`, `points::variable_density` | bitwise given `ranking` |
| 6 | `fractional_variable_density` | same family (subclass differs in schedule only) | bitwise given `ranking` |
| 7 | `spiral` | `traj::spiral`, `traj::golden_spiral_ordering`, `rank::Ladder` | as row 4 |
| 8 | `random_cartesian` | `Family::RandomCartesian`, `points::random_cartesian` | bitwise given `ranking` |
| 9 | `poisson_disk` | `masks::poisson` | not ported here: already native |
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
| 30 | `PhysicsInformedMasking` loader patterns | `LinePlan::loader`; `sle_kappa` via row 27; `equispaced` is `masks::lattice`, the lattice of row 21 around the loader band, cut to the acquired lines of each item (also the `equispaced` of row 33, whose `partial_fourier` takes its lines from `lines::partial_fourier_lines`, as the accelerator family does) | bitwise given `chosen`; `equispaced` has no Python owner |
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

The `ZNormalization` stage takes `zero_std`: `refuse` (default) raises on a constant item;
`add_eps` with an `eps` divides by `std + eps`, so a constant item becomes zeros. CPU and CUDA.
`ImageNormalizationTransform`'s z-score follows the same option: `refuse` raises on a constant image
(on CUDA through the item's status, `gpu.check()`), `add_eps` maps it to zeros.

`ImageNormalizationTransform` takes complex64 on the CPU and on CUDA (`gpu_stage.stage`), with the
same bits (complex128 on the CPU only). Z-score and min-max run on the modulus and return float32.
The percentile divides the complex image by the quantile of its modulus and returns complex64; its
`out_range` scales both parts and shifts the real one, as torch does. `clamp` on a complex image
raises, and `none` returns the image unchanged. `gpu.transform` takes float32 only.

| # | inventory row | Rust | parity |
|---|---|---|---|
| 1 | `NormalizationStrategy` enum and aliases | — | not ported: configuration |
| 2 | `normalize_percentile` | `norm::{quantile_scale, divide}` | bitwise (output and scale) |
| 3 | `denormalize_percentile` | `kspace_denormalize_into` (`Step::Mul`) | bitwise |
| 4 | `normalize_zscore` | `norm::zscore` (`eps = Some`) | output within 8 eps of its range, stats 4 eps (float64 accumulation) |
| 5 | `normalize_minmax` | `norm::minmax` | bitwise; constant input returned unchanged |
| 6 | `normalize_tensor` dispatcher | — | not ported: dispatch over rows 2, 4, 5 |
| 7 | `compute_magnitude` | `magnitude_threads`, `stats::stacked_magnitude`, `Unary::Abs` | within one ulp, not bitwise: torch's CPU float32 `sqrt` is not correctly rounded (bits 1059425356 give 1062067552, IEEE 1062067553) and its complex128 `abs` is not IEEE `hypot`, while the native library rounds correctly; layout given explicitly (`pairs`). Owner decision: the owner pairs any real tensor with an even first dim as Re/Im, a multi-channel magnitude image included (reached from `ImageNormalizationTransform`) |
| 8 | `compress_kspace_log` / `decompress_kspace_log` | `map::log_rescale` | 4 ulp (libm against SLEEF, then a divide and two products) |
| 9 | `compress_magnitude_log` / `decompress_magnitude_log` | existing `unary_into` (`log1p`; `clamp` then `expm1`) | 1 ulp; no new binding |
| 10 | `_log_magnitude_rescale` | `map::log_rescale` | as row 8 |
| 11 | `kspace_image_domain_scale` | `scale::image_scale` (`Keep::All`) | rtol 1e-5 (FFT) |
| 12 | `normalize_kspace_robust` | `kspace_normalize_into` | 4 ulp (bitwise without log) |
| 13 | `denormalize_kspace_robust` | `kspace_denormalize_into` | 4 ulp (bitwise without log) |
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

`sense_combine_into(min_support_frac=None)` is the undivided adjoint `sum conj(S) x`. The tensor op
`coil_ops.sense_combine` (`coils:sense_combine`) picks it or the CUDA `cb_combine` by device;
CUDA takes complex64 only.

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

### Coil maps by power iteration

`coils::power_iter` (and `power_iter/` on CUDA) gives each pixel the eigenvector with the largest
eigenvalue of the coil covariance `R = x x^H` averaged over the `k x k` pixels around it: the
adaptive combination of Walsh et al. (2000) for white noise, so whiten the data first if the coils
differ in noise. For an even `k` the window starts `k / 2` pixels before the pixel; at the border
it is filled with zeros.

- **Start and phase.** The covariance of the whole slice gives one reference vector, a virtual
  coil. Each pixel starts there, takes `num_iter` steps `v = R v / ||R v||`, and gets the phase that makes
  its product with the reference real and positive. Nothing is random. Where the reference sees
  less than a thousandth of a pixel's signal, the pixel starts from its strongest coil instead.
- **Convergence.** A step shrinks the rest of the start by the ratio of the second eigenvalue to
  the first. That ratio is near 1 only where noise dominates the window; `espirit` solves for the
  eigenvector directly.
- **Limits.** The phase of the map turns quickly where the sensitivities are nearly orthogonal to
  the reference. A map cannot be smoother than its input: from a few central k-space lines the
  coil images have dark lobes, and there the direction is noise.
- **No signal.** A pixel whose window is exactly zero in all coils has zero maps. A slice with a
  sample that is not finite is NaN; the other slices of the batch are not affected.
- **Memory.** The covariance exists for a band of rows at a time: 32 rows per thread (8 above 32
  coils) on the CPU, and as many as fit 256 MiB on CUDA, for at most 128 coils.

### Coil maps by root sum of squares

`coils::csm_rss` (and `power_iter/rss.rs` on CUDA) divides the coil images of the centre of k-space
by the root of their summed squares. The centre is the `acs_size` square (24 by default, at most the
matrix), centred on DC, under a separable Hann window `0.5 + 0.5 cos(2 pi d / n)`, with `d` the
distance from DC in lines and `n` the width; the rest of k-space is zero, so undersampled lines do not
enter and the maps lie on the grid of the image. Without the window the edge of the square rings
into the maps.

- **Phase.** The maps hold the phase of the low-resolution image, which `espirit` and `power_iter`
  remove. The combined image loses that phase.
- **Accuracy.** On a simulated head of 128 x 128 pixels with eight known sensitivities and noise, the coil vectors are off by
  1.3 degrees (RMS) with 24 lines, 4.6 with 8 (the object blurs into the maps) and 1.6 with 32 (more
  noise).
- **Limits.** Where the object has no signal the maps are noise of unit norm.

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
