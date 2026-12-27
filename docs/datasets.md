# Dataset classes

The dataset classes and the owner decisions behind them.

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
| 7 | CorticalSurfaceDataset | cortical_surface_dataset.py:64 | D | npy, GIFTI/CIFTI/curv | #12 dict + flatten grid | sibling grid file | **ported** as a configuration of row 12's family `fmri_volume` (no family of its own; shell `plane/datasets/cortical_surface.py`): a grid companion is a `grid` link, read by its suffix (`datasets/surface.rs`: `.gii` through `core::gifti`, `.nii`/`.nii.gz` through `core::cifti`, anything else as `.npy`) in float32 and the file's own shape, and served as `_cortex_flatten_grid_override`; a FreeSurfer `.curv` companion raises `NotImplementedError` by name, because it holds one scalar per vertex and `grid_sample` needs `(H, W, 2)` coordinates; no route, so no spec derivation |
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
| 29 | BurgersDataset | pde_synthetic.py:219 | F | synthetic | (1,N,1,1) u0 / uT | IC → solution | **ported** (`datasets/burgers.rs`, `grf.rs`; `kernels/fft` `Conv::Plain`): owner seed `seed_offset + i`, Philox draws; distribution-equal (KS); from injected owner draws the field <= 2e-6 and the solve <= 2x the owner's own one-ulp sensitivity (measured per case); NaN served where the owner's scheme diverges (N >= 256) |
| 30 | DarcyDataset | pde_synthetic.py:273 | F | synthetic | (1,H,W,1) a / u | a → u | **ported** (`datasets/darcy.rs`; band Cholesky in `kernels/linalg/chol.rs` where the owner calls SuperLU): as row 29; the solve <= 2x the owner's one-ulp sensitivity |
| 31 | PngPairedDataset | png_paired_dataset.py:85 | C | PNG | pair (1,H,W,1), opt. lesion | common name | **ported** (`datasets/png_pair.rs`), below; every option served |
| 32 | PreprocessedMRIDataset | preprocessed_dataset.py:89 | I | pt, npy, NIfTI | `input`/`graph`, `target` | stem ids | **ported** (`datasets/preprocessed.rs`, family `preprocessed`), below: the index, filters and split are the owner's (the shell builds the owner); every task, artifact and output domain; `graph` through the owner's `image_to_graph` (a Python step, no Rust graph kernel); derived by `preprocessed_options` (shell and spec) |
| 33 | QuantitativeMapDataset | quantitative_dataset.py:137 | D | NIfTI, npy, pt, DICOM dirs | record: contrasts, maps | inputs → maps | **ported** (`datasets/quantitative.rs`, family `quantitative`): DICOM directories as `dicom_series` reads them, (1, x, y, z), where the owner gave (1, slice, row, column), NIfTI as `get_fdata` then `float_dtype(stored)` (through float64), `.npy`/`.pt` `as_float`; `torch.cat` with float promotion; `units: normalized` on `kernels::norm::minmax`; derived by `quantitative_options` (shell and spec); refused by name: a scaled NIfTI held other than float32, `normalized` on a float16 map |
| 34 | RecordedSubjectsDataset | recorded_subjects.py:18 | I | in memory | base item + `split_records()` | — | Python by design: routing, returns the base dataset's item untouched |
| 35 | SliceDataset | slice_dataset.py:80 | C | npy (2,H,W) | slice: `input` ULF, `target` HF (1,H,W,1) | channels of one file | **ported** for `.npy` (`datasets/slice_npy.rs`), below; the other `load_tensor_from_file` formats raise by name |
| 36 | SliceVolumeDataset | slice_dataset.py:255 | I | wraps a volume dataset | K-slice window | (base, start) map | **ported** (`plane/datasets/slice_volume.py` over any plane base; header shape through `nifti_disk_shape`), below; another nibabel header format raises by name |
| 37 | UniversalMRIDataset | universal_dataset.py:133 | A | HDF5 (also NIfTI/DICOM routes) | record (file or slice), below | target = input | **ported** for `fastmri_h5`, every coil mode and the composable plan; `coil_map_source` (`keep_measurement`) served through the row-15 reader; `image_domain_crop_or_pad` served (`datasets/fov_crop.rs`); raises kept: `missing: estimate` on the map store, a loaded `sensitivity_path` (an HDF5 read the Rust readers cover; not done); **ported** for `io_strategy: nifti` (the `nifti` and `nifti_paired` routes, `datasets/nifti_volume.rs`, family `universal_nifti`, below) with what those routes pass; **ported** for the `dicom` route (`io_strategy: nifti` over DICOM files and folders, whole or by slice, in the NIfTI route's axes and frame, `datasets/universal_dicom.rs`; not the owner's layout, below) |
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
`fastmri_h5`, `paired_io_strategy`, `coil_map_source` with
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
(from the code; synthetic fixtures cannot measure it). `image_domain_crop_or_pad=[h, w]`
(`datasets/fov_crop.rs`) resizes the k-space through its image before the coil head, keeps the
never-acquired lines exact zeros, refuses an image item and stamps the spacing of the resized
plane; allclose 1e-6 to the torch reference, CPU (dataset items have no device kernel)
(`tests/test_datasets_crop.py`). Voxel spacing is read at construction, once
per file; the owner parses the header per item. The item, its images and the `Subject` are
built in Rust (`py/datasets_item.rs`, through `_plane_rebuild`, no `__init__`). Bitwise against the owner
(allclose where a coil mode runs an FFT)
(`tests/unit/data/plane/datasets/test_universal.py`); a slice item reads its slice only
(`native/tests/test_datasets_index.py`, read-syscall bytes).

Options (`datasets/options.rs`): the core reads every option by name, each one required (the
Python shells pass the defaults, `rss_volume_pairing="slice_interleave"` included), and raises on
a name no read asked for, so an option is served or refused, never ignored. An option read as a
float takes an int as well and never a bool, for datasets and transforms alike (`number_of`,
`sample/args_read.rs`); a list option takes a list or a tuple. A file's format is read from its
suffix in any case (`datasets/suffix.rs`). `plane_spec_check` refuses a dataset without an option
the member it picks requires (`layout: frames` without `total_frames`) and an unknown member, before
any file opens. `num_virtual_coils`,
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
`RuntimeError` texts. A drawn `input_repetition` is served as above (row 16).
`same_repetition` without the stack or extras decodes only the drawn link and stamps no
`nex_shift_source`: damage in another link's data goes unseen (no note), while an unreadable header
or drawn link reads the whole group and draws again only if the drawn link failed. Parity: 11 option sets x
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
`target` (its own file with its own affine, also when that is not the primary's; or a new image
over the primary), then the row-37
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

**Row 37 on `dicom`** (`datasets/universal_dicom.rs`, family `dicom_series`). A DICOM file or folder is
served with the axes (x, y, z) and the RAS frame of a NIfTI item, so training needs no conversion:

- **Array** `(1, X, Y, Z)`: column, row, slice, slices ascending along the slice normal. With a slice
  index the item is `(1, X, Y, 1)`, and only that slice's file is read. Raw samples, or float64 where a
  slice is rescaled, held as `.to(float_dtype(read))`.
- **Affine** RAS, of the whole volume on a slice too, as the NIfTI route gives the header's. The axes
  are always right-handed: a volume stored left-handed comes back with its slices reversed and an
  affine that says so.
- **Direction of an axis** is that of the file, in both routes. A DICOM scan and the NIfTI file a
  converter made of it can therefore hold mirrored arrays with equally correct affines. Before mixing
  the two, or comparing them voxel by voxel, pass both through
  `spectramr_io.reorient.canonical_tensor(x, affine)`, which makes them equal
  (`test_a_scan_and_its_conversions_are_equal_once_canonical`).
- **Volumes.** A folder of several (echoes, b-values, magnitude and phase, time points, series) needs a
  name. An entry is `(path, slice, group, links, meta, derived)`, where `derived` may hold
  `("volume", name)` and, with a `target` link, `("target_volume", name)`; the names are those of
  `read.list_dicom`. Without a name such a folder raises with the names it holds. Input and target may
  be volumes of one folder.
- **Refused by name**: a volume without position, orientation, pixel spacing or (one slice) slice
  thickness; colour images; a NIfTI file, as input or as target; a volume name on a NIfTI entry.

The first read of a volume in a process parses the headers of its folder; they stay in the reader cache,
and a later read, whole or one slice, costs a `stat` of the folder and of the files it picks, and their
pixels. Other files of the folder are not looked at. When the folder or a picked file has changed, the
folder is read again. Headers are kept under a budget of 64 MiB per process, about 180 folders of 176
slices. Slices drawn at random from more folders than that parse a folder's headers again at almost
every item: raise it with `reader_cache_configure_memo(budget_bytes)` in the main process and in each
worker's `worker_init_fn`, and read `memo_evictions` in `reader_cache_stats()`. Nothing is written beside the data, so any number of processes may read a folder.
`staged_first_use` lists the files of a folder, not the folder, so a node-local copy can be made and
registered file by file. [manifests.md](manifests.md#dicom-folders) builds the records.

This replaces a layout of (1, slice, row, column) beside the reader's LPS affine, which described other
axes than the array had. The `quantitative` family reads its DICOM map folders the same way, (1, x, y, z)
as its NIfTI files, and serves no affine; before, they were (1, slice, row, column). A map folder of
several volumes raises with their names. Tests:
`test_dicom_dataset.py`.

Measured 2026-12-26 on a 256x256x176 int16 series, one thread, warm page cache, medians of 11 to 15 items,
three processes each: a whole volume takes 100 to 109 ms, where the old layout, which permuted nothing,
took 36 to 41 ms; the same volume as an uncompressed NIfTI file takes 86 to 93 ms, since both routes
turn the stored order into (x, y, z). Peak memory is 71 to 72 MiB over the import floor, 68 to 70 before
(the item is 44 MiB of float32). One slice takes 20 to 23 ms the first time in a process and 0.6 ms after
that, at 8 MiB; it was refused before.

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
