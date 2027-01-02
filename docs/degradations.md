# Sim2Rank degradations

The degradation table, its parity against the Python owners and its throughput.

`sio.Degrade` runs every row of the 2-D and the volume table on a subject (stage `Degrade`,
`transforms/project/degrade.rs`; its rows come from `degrade/served.rs`, which reads the tables). The
Sim2Rank stage below runs the 2-D rows on the image `input` with the seeds of a run.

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
| `b0_map_hz`, `trajectory`, `readout_times_s` | offres_blur_noncartesian | `catalogue/sequence_offres.py` | real: `[B\|1, 1\|C, H, W]` Hz; `[2, N]` radians per voxel with `[N]` s; optional |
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
| 29 | registry | partial_fourier (D24) | ii | k | FFT, last lines of `axis` (`ky` default, or `kx`) zeroed (`kspace::scale`) | none | ported |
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
| 43 | registry | mechanical_vibration (D43) | iii | k | FFT, per-line shift ramp per sample (`kspace::ramp`); `axis` (`pe`/`ro`, default drawn per sample) | gen: 2 uniforms per sample | ported |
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
| 59 | registry | offres_blur_noncartesian (D59) | iv | img | time-segmented forward on one `kernels::nufft` plan (per segment `image_to_grid` then `interp_at` on the samples the segment's hat weight reaches, the owner's float32 weights), plain forward and ramp-DCF-weighted adjoint, centre gain by the same pair; `masks::traj::{golden_angle_radial, ramp_dcf}` (new: the owner's float64 angle and `RadialDCF`, not `radial`/`radial_dcf`), field by `smooth::smooth_field` (`degrade/offres.rs`); inputs `b0_map_hz` (`[B\|1, 1\|C, H, W]`) and `trajectory` `[2, N]` with `readout_times_s` `[N]` (`degrade/offres_inputs.rs`; host arrays on both devices) | gen: 16 uniforms per sample, drawn before the θ = 0 shortcut, none with a given map | ported (change `out - x` within 2e-3 of the owner's change, `OFFRES_RTOL`; owner against the exact time-segmented operator 7.3e-4, native 3.5e-5, native against owner 7.2e-4) |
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

### Volume transmit, contrast and parallel-imaging axes (`tests/test_degrade_volume_contrast.py`)

`degrade_volume_into` and `gpu_volume.degrade_volume` run b1_transmit, dielectric_b1,
imperfect_fat_sat, imperfect_inversion, sar_limited_flip, field_contrast, gfactor_noise and
pi_residual_aliasing on `(B, C, D, H, W)` in both modes (`degrade/volume/contrast/`). They reuse the
slice laws on `(B, C, D H, W)`, so a statistic (the calibration mean, the `p99`, the support) is the
whole volume's; the fields and seeded coil maps are functions of `(z, y, x)`. `kappa_map`,
`fat_map`, `b0_map_hz` and the inversion's `qmaps` broadcast to the 5-D input as torch broadcasts;
the `qmaps` of field_contrast must be `(1|B, 1|C, D, H, W)`, `coil_maps` `(1|B, C, [D,] H, W)`.

- The first four and field_contrast run in the input's dtype: a real image keeps its sign. The other
  three return `|y|` of a real image.
- `acceleration` is `(R_pe, R_slice)` and `caipi_shift` the CAIPI shift: the aliased sets live on the
  `(D, H)` plane (`coils/alias.rs`).
- sar_limited_flip is the slice op on `(B, C D, H, W)` in both modes: each slice, or each kz
  partition, is its own ky echo train.
- On CUDA a singular SENSE solve, where the host raises, is reported by `gpu_status.check`. A `p99`
  over more than 2^24 values (`C D H W` of a sample for gfactor_noise, `D H W` of a channel for
  imperfect_fat_sat) is refused there, as in the slice stage.
- Parity given the owner's draws, relative to the output's peak: within 9e-7 of the owner for the
  float32 axes. The owner solves SENSE in complex64, this crate in float64; against the owner run in
  complex128 gfactor_noise is within 5e-7 and pi_residual_aliasing within 7e-6, while the complex64
  owner is itself up to 3e-2 away from that on ill-conditioned maps.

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
