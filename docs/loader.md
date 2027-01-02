# Samplers, transforms and collate

Patch samplers, the project transforms and the collate strategies.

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

A worker keeps up to two volume buffers that a layout pass has emptied and reads its next item into
them (`sample/array/spare.rs`); they are freed when the pass ends. Without this the kernel zeroes
every page of a new buffer for each volume.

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
| 15 | `CoilCombineTransform` | `kspace_coil_transforms.py:115` | 2 | Rust stage | `coils::kspace` (shared with the dataset coil modes), `coils::combine::sense`, `kernels::math::reduce::rss`; the FFT is `kernels::fft::fft2c` | float32 rounding (FFT, sums); even real channels read as Re/Im pairs named `_real_input`; `rss` on an even slice count pairs adjacent slices as the owner's `fft2c` (S = 2, 3, 4 tested), named `_rss_volume_pairing`; keys reading one buffer are combined once, each with its own output |
| 16 | `ESPIRiTSensitivityTransform` | `espirit_sensitivity.py:84` | 2 | Rust stage | `coils::espirit::espirit_threads` per slice, `kernels::math::elementwise::magnitude_threads`; per-instance byte-budgeted map cache (`EspiritCacheCore`), with an opt-in disk layer (`cache_dir`, below) | maps 1e-4 against the owner on complex128 sources; on complex64 sources 5e-3 against the owner's complex64 run, which is itself 3e-3 off its complex128 one, while the plane's complex64 maps are 4e-8 from it (estimate accumulates in f64); stamps bitwise; owner's ACS refusals and messages; published-map mismatch raised as `ValueError` (owner: its subclass `CoilMapMismatchError`) |
| 17 | `ImageNormalizationTransform` | `normalization.py:1678` | 3 | Rust stage | `kernels::norm::{zscore, minmax, quantile_scale, divide, stats}` | min-max and percentile of `\|x\|` bitwise; paired layouts 1e-6 (torch's CPU float32 `sqrt` is not correctly rounded); z-score 8 eps; float64 and complex128 too (complex128 1e-12: torch's `abs` is not IEEE `hypot`) |
| 18 | `KSpaceNormalizationTransform` | `normalization.py:1192` | 3 | Rust stage | `kernels::norm::{scale::image_scale, stats::crop2, quantile_scale, divide, map::log_rescale}`, `masks::rules::{acs_lines, acs_window}` | `kspace` scale of complex k-space bitwise; interleaved and log 1e-5 (torch's float32 `sqrt`); image domains 1e-5 (FFT); stamps as the owner's; owner's magnitude-shape centre patch named `_patch_dims` |
| 19 | `NoiseGateTransform` | `ulf_noise_gate.py:78` | 3 | Rust stage | `kernels::select::order::kth`, `sample::cast` | bitwise (float32, float64, integers lifted to float32; NaN, ties, signed zeros) |
| 20 | `NormalizeTransform` | `transforms.py:11` | 3 | Rust stage | `kernels::norm::map` through `map_into` (an `nn.Module` on a tensor, no caller) | bitwise float32/float64, integers lifted to float32, strided input; float16, bfloat16, complex and autograd tensors refused by name; CUDA by torch, bitwise |
| 21 | `ForegroundMaskExtractor` | `foreground_mask_extractor.py:69` | 3 | Rust stage | `kernels::select::quantile_torch`, `magnitude_threads`; sidecar lookup stays in the shell (file read) | real inputs bitwise; complex `\|z\|` 1 float32 ulp; owner's refusals and messages |
| 22 | `PhysicsInformedMasking` | `tio_physics.py:78` | 4 | Rust stage | `masks::loader::plane` over `masks::line_sets::LinePlan::loader` and `masks::sle::{loader_mask, sle_budget}`; per-instance mask cache (`LoaderMaskCore`, picklable) | every output bitwise given the owner's mask (3 patterns, both line axes, float32/float64, real/complex/absent target); native band, budget and realised acceleration equal; outer draws Philox (seed `line_mask + n_lines`) by distribution; `input` and `measured_kspace` read one buffer, copied by the first in-place write; masks the item's own `measured_kspace` where the dataset serves one (`project::acquired_source`, stamped `mask_source_key`), where the owner masked `kspace` (on M4Raw the target); the fourth pattern, `equispaced` (every R-th line counted from line 0, a fixed offset with no draw, integer R), has no owner in Python: it samples only the lines the item acquired and refuses an all-zero item, a gap in the acquired lines, a centre block that reaches outside them and a mask that would sample no line |
| 23 | `AcquiredMeasurement` | `acquired_measurement.py:51` | 4 | Rust stage | line support per slice in the data's precision | bitwise (interleaved/complex, float32/float64, both axes, NaN lines); both guards and messages |
| 24 | `ComplementaryRepMasking` | `complementary_rep_masking.py:186` | 4 | Rust stage | `masks::rep::{pair_1d, grid_2d, m2_2d}`, `masks::traj`, `masks::poisson` (`masks::rep_draw`) | bitwise given the owner's draws, every mode, pattern and dtype (NaN, inf, signed zeros); owner's budget and refusal messages; native draws Philox keyed `(seed, file_id, slice, m1/m2)`, fixed across passes, by property; `poisson_disk` python backend by distribution; `equispaced` (`masks::lattice`, shared with row 22) and `partial_fourier` (`masks::rep_partial`; `pattern` is then the block `{name: partial_fourier, fraction, side}`) have no owner in Python. `partial_fourier` samples one run of `round(acquired lines x fraction)` of the acquired lines, `fraction` in `[0.5, 1)`, from the `positive` or `negative` edge at least through the centre; it draws nothing, takes acceleration 1 and no `independent` mode, and refuses a run that does not hold the centre line and the whole centre block |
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
| 60 | `Sim2RankDegradationTransform` | `sim2rank_degradation.py:62` | 6 | Rust stage | `degrade::apply` (the registry, core and twin sources, unchanged); `transforms::project::sim2rank` lays out `(C, W, H, D)` as the canonical `(D, C, PE, RO)` and draws `(theta, master seed)` per sample | `gibbs` (no draws, FFT) against the owner with `(theta, master)` injected: within `FFT_RTOL` 1e-6 of the image's peak, float32 and complex64, both PE axes (the kernel is not bitwise to the owner here: native `degrade_into` differs from `apply_registry_axis` by 5e-7); `voxel_mm` from the image's affine spacing for every op that declares it (D64, D65 and the other voxel ops; `tests/unit/data/plane/project/test_sim2rank_voxel_mm.py`: D64 within `G_RTOL` 1e-5 and D65 within `PI_RTOL` 5e-4 of the owner given its injected kernel draws, `gradient_delay` within `FFT_RTOL`), a spacing that is not three positive sizes raising for every op as the owner's geometry does; planned and refused ops raise by name, at construction and on apply; `input_keys` raises by name (not yet served); float64 refused by name; native draws fixed per sample, equal in distribution only; applied draws not returned |
| 61 | `DigitalTwinDegradation` | `tio_physics.py:501` | 6 | Rust stage | the shell reads a plan off the owner's twin (`plane/project/digital_twin_plan.py`: each enabled stage at `_get_effective_cf`, the twin's levels, the scanner profile's field scale, readout bandwidth, chemical-shift pixels, fat fraction and shift model); `degrade::apply_plan` runs the stages; `transforms::project::digital_twin` reads the k-space of `project::acquired_source`, `ifft2c`, plan, `fft2c`, writes `input` and an absent `target`, and runs a padded `acquired_extent` slice at its native size (`TwinProvider._run`) | each stage within its op bound plus one `FFT_RTOL` (1e-6, the twin's k-space pair that the plan does not share; `b0_distortion` 4x) given the owner's torch draws, 3 scanner profiles; the stage equals the owner's layout, FFT round trip and unpad/pad within `FFT_RTOL` of the peak given the same twin call; draws: one master seed per sample keyed (run seed, file id, slice), no pass index, equal in distribution only; refused by name: `degradation_only=False` (markers, coil-map RSS), `motion_composite`, non-rigid motion, registry axes in `progressive_degradations`, `noise_covariance` other than white, `multislice_2d`/`volume_3d` profiles, a mask axis other than the PE axis, `magic_angle` with markers, a crop or window of an acquisition, an undersampling twin on a padded slice |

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

### ESPIRiT maps on disk

`EspiritCacheCore(cache_max_mb, loader_chain, cache_dir=None)` with an absolute `cache_dir` keeps each
estimate in a file under it, and a later pass, worker or job reads the file instead of estimating.
It is off by default, works with `cache_max_mb=0` (disk only) or behind the memory budget, and is
allowed on the train chain. A directory that cannot be created or written raises when the cache is
built.

- A file is named by the blake2b-256 of all the estimate reads: format and estimator versions,
  recipe, kernel backend, source, shape, dtype and ACS bytes. The scan's identity is not in it.
- A read checks the length, the header and a checksum of the maps. A file that fails is estimated
  again and replaced, and counted in `rejected`. The maps served are the estimate's, bit for bit.
- A write that fails keeps the maps, stops further writes in that process and is reported by
  `disk_stats()` (`hits`, `misses`, `rejected`, `writes`, `write_failed`, `bytes`, `write_error`),
  which counts per process.
- Nothing is evicted. A complex64 slice takes `8 x C x H x W` bytes (2 MB at 4 coils, 256 x 256), a
  complex128 one twice that. A killed process can leave one hidden temp file per write in flight.
- `ESTIMATE_VERSION` (`transforms/project/espirit_disk.rs`) goes up with any change that moves the
  maps' bits; a test pins the two together.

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
