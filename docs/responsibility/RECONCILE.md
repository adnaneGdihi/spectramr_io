# Reconcile pass

Cross-area merge of responsibilities that named one capability, and the verified duplicate list. The map is rebuilt with `python3 -I docs/responsibility/check_map.py --merge`.

Counts: 587 responsibilities before (439 owned, 142 split, 6 duplicate), 419 after (299 owned, 101 split, 19 duplicate). 168 IDs dropped; dropped numbers are never reused.

## Merges

| surviving ID | merged IDs | why |
|---|---|---|
| R-CORE-016 | R-PYAPI-024 | PyO3/Python shim of the host owner |
| R-CORE-021 | R-PYAPI-025 | PyO3/Python shim of the host owner |
| R-CORE-022 | R-CUDART-020, R-PYAPI-026 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-CORE-057 | R-PYAPI-019 | PyO3/Python shim of the host owner |
| R-CORE-058 | R-PYAPI-009 | PyO3/Python shim of the host owner |
| R-CORE-064 | R-PYAPI-010 | PyO3/Python shim of the host owner |
| R-CORE-069 | R-PYAPI-007 | PyO3/Python shim of the host owner |
| R-CORE-070 | R-PYAPI-012 | PyO3/Python shim of the host owner |
| R-CORE-071 | R-PYAPI-008 | PyO3/Python shim of the host owner |
| R-CORE-091 | R-PYAPI-016 | PyO3/Python shim of the host owner |
| R-CORE-097 | R-PYAPI-048 | PyO3/Python shim of the host owner |
| R-CORE-099 | R-PYAPI-049 | PyO3/Python shim of the host owner |
| R-CORE-101 | R-CORE-100 | tidy: glue/test-support row |
| R-CUDART-001 | R-CUDASUBJ-007 | CUDA body/launcher of the same capability |
| R-DATA-003 | R-PYAPI-056 | PyO3/Python shim of the host owner |
| R-DATA-023 | R-PYAPI-070 | PyO3/Python shim of the host owner |
| R-DATA-024 | R-PYAPI-065 | PyO3/Python shim of the host owner |
| R-DEG-001 | R-CUDADEG-001, R-CUDADEG-002, R-PYAPI-051, R-PYAPI-053 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-DEG-007 | R-CUDADEG-013 | CUDA body/launcher of the same capability |
| R-DEG-008 | R-CUDADEG-012, R-CUDADEG-017 | CUDA body/launcher of the same capability |
| R-DEG-010 | R-CUDADEG-011 | CUDA body/launcher of the same capability |
| R-DEG-013 | R-CUDADEG-014, R-CUDADEG-033 | CUDA body/launcher of the same capability |
| R-DEG-015 | R-CUDADEG-005, R-CUDADEG-006 | CUDA body/launcher of the same capability |
| R-DEG-016 | R-CUDADEG-015 | CUDA body/launcher of the same capability |
| R-DEG-018 | R-CUDADEG-010 | CUDA body/launcher of the same capability |
| R-DEG-019 | R-CUDADEG-034 | CUDA body/launcher of the same capability |
| R-DEG-020 | R-CUDADEG-008 | CUDA body/launcher of the same capability |
| R-DEG-021 | R-CUDADEG-009 | CUDA body/launcher of the same capability |
| R-DEG-022 | R-CUDADEG-007 | CUDA body/launcher of the same capability |
| R-DEG-023 | R-CUDADEG-020, R-CUDADEG-027 | CUDA body/launcher of the same capability |
| R-DEG-024 | R-CUDADEG-018 | CUDA body/launcher of the same capability |
| R-DEG-026 | R-CUDADEG-024 | CUDA body/launcher of the same capability |
| R-DEG-028 | R-CUDADEG-019 | CUDA body/launcher of the same capability |
| R-DEG-029 | R-CUDADEG-030 | CUDA body/launcher of the same capability |
| R-DEG-030 | R-CUDADEG-026 | CUDA body/launcher of the same capability |
| R-DEG-031 | R-CUDADEG-025 | CUDA body/launcher of the same capability |
| R-DEG-032 | R-CUDADEG-029 | CUDA body/launcher of the same capability |
| R-DEG-033 | R-CUDADEG-028 | CUDA body/launcher of the same capability |
| R-DEG-034 | R-CUDADEG-021 | CUDA body/launcher of the same capability |
| R-DEG-036 | R-CUDADEG-023 | CUDA body/launcher of the same capability |
| R-DEG-038 | R-CUDADEG-016 | CUDA body/launcher of the same capability |
| R-DEG-039 | R-CUDADEG-022, R-CUDADEG-031, R-CUDADEG-032, R-PYAPI-052 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-KERN-001 | R-CUDART-003, R-PYAPI-034 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-KERN-013 | R-CUDART-022, R-PYAPI-027 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-KERN-025 | R-CUDART-032 | CUDA body/launcher of the same capability |
| R-KERN-039 | R-CUDART-013, R-PYAPI-035 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-KERN-040 | R-CUDART-014 | CUDA body/launcher of the same capability |
| R-KERN-044 | R-CUDART-015, R-PYAPI-047 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-KERN-054 | R-CUDART-021, R-PYAPI-050 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-MASKCOIL-003 | R-CUDART-010, R-PYAPI-073 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-MASKCOIL-007 | R-CORE-105, R-CORE-106 | tidy: glue/test-support row |
| R-MASKCOIL-009 | R-PYAPI-076, R-PYAPI-077 | PyO3/Python shim of the host owner |
| R-MASKCOIL-010 | R-CUDART-011 | CUDA body/launcher of the same capability |
| R-MASKCOIL-012 | R-PYAPI-074, R-PYAPI-075 | PyO3/Python shim of the host owner |
| R-MASKCOIL-013 | R-CUDART-009, R-PYAPI-078 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-MASKCOIL-016 | R-CUDART-012, R-PYAPI-079, R-PYAPI-080 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-MASKCOIL-017 | R-CUDASUBJ-019, R-PYAPI-041, R-TRDEV-017, R-TRPROJ-010 | CUDA body/launcher of the same capability; device description of the same stage; PyO3/Python shim of the host owner; host stage duplicate row |
| R-MASKCOIL-018 | R-CUDASUBJ-022, R-TRDEV-018, R-TRPROJ-011 | CUDA body/launcher of the same capability; device description of the same stage; host stage duplicate row |
| R-MASKCOIL-019 | R-CUDASUBJ-023, R-PYAPI-042, R-TRDEV-016, R-TRPROJ-009 | CUDA body/launcher of the same capability; device description of the same stage; PyO3/Python shim of the host owner; host stage duplicate row |
| R-MASKCOIL-020 | R-CUDART-018, R-CUDASUBJ-024, R-TRDEV-020, R-TRPROJ-013 | CUDA body/launcher of the same capability; device description of the same stage; host stage duplicate row |
| R-MASKCOIL-021 | R-CUDART-017, R-PYAPI-044 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-MASKCOIL-022 | R-CUDART-019 | CUDA body/launcher of the same capability |
| R-MASKCOIL-023 | R-PYAPI-043 | PyO3/Python shim of the host owner |
| R-MASKCOIL-026 | R-CUDART-016, R-PYAPI-046 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-SAMP-009 | R-TRPROJ-005 | host stage duplicate row |
| R-SAMP-016 | R-PYAPI-037 | PyO3/Python shim of the host owner |
| R-SAMP-018 | R-PYAPI-022 | PyO3/Python shim of the host owner |
| R-SAMP-026 | R-PYAPI-057 | PyO3/Python shim of the host owner |
| R-TRDEV-002 | R-PYAPI-072 | PyO3/Python shim of the host owner |
| R-TRDEV-003 | R-PYAPI-058 | PyO3/Python shim of the host owner |
| R-TRDEV-005 | R-CUDART-028, R-CUDASUBJ-015 | CUDA body/launcher of the same capability |
| R-TRDEV-007 | R-CUDART-027, R-CUDART-029, R-CUDART-031 | CUDA body/launcher of the same capability |
| R-TRDEV-008 | R-CUDASUBJ-014 | CUDA body/launcher of the same capability |
| R-TRDEV-009 | R-CUDART-030 | CUDA body/launcher of the same capability |
| R-TRDEV-010 | R-CUDART-026 | CUDA body/launcher of the same capability |
| R-TRDEV-011 | R-CUDART-024 | CUDA body/launcher of the same capability |
| R-TRDEV-012 | R-CUDART-025, R-CUDASUBJ-016 | CUDA body/launcher of the same capability |
| R-TRDEV-013 | R-CUDART-023, R-CUDASUBJ-001, R-PYAPI-084 | CUDA body/launcher of the same capability; PyO3/Python shim of the host owner |
| R-TRDEV-014 | R-CUDASUBJ-005 | CUDA body/launcher of the same capability |
| R-TRPROJ-001 | R-TRPROJ-004 | host stage duplicate row |
| R-TRPROJ-006 | R-CUDASUBJ-030, R-TRDEV-033 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-007 | R-CUDASUBJ-010, R-TRDEV-022 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-008 | R-CUDASUBJ-011 | CUDA body/launcher of the same capability |
| R-TRPROJ-012 | R-CUDASUBJ-021, R-TRDEV-019 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-014 | R-CUDASUBJ-013, R-TRDEV-023 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-015 | R-CUDASUBJ-028 | CUDA body/launcher of the same capability |
| R-TRPROJ-016 | R-CUDASUBJ-027, R-TRDEV-028 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-017 | R-CUDASUBJ-029 | CUDA body/launcher of the same capability |
| R-TRPROJ-019 | R-CUDASUBJ-026, R-TRDEV-030 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-022 | R-CUDASUBJ-047 | CUDA body/launcher of the same capability |
| R-TRPROJ-024 | R-CUDASUBJ-036 | CUDA body/launcher of the same capability |
| R-TRPROJ-025 | R-CUDASUBJ-035 | CUDA body/launcher of the same capability |
| R-TRPROJ-026 | R-CUDASUBJ-037, R-TRDEV-026 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-027 | R-CUDASUBJ-038 | CUDA body/launcher of the same capability |
| R-TRPROJ-028 | R-CUDASUBJ-033 | CUDA body/launcher of the same capability |
| R-TRPROJ-029 | R-CUDASUBJ-031, R-TRDEV-029 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-030 | R-CUDASUBJ-039, R-TRDEV-027 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-032 | R-CUDASUBJ-040 | CUDA body/launcher of the same capability |
| R-TRPROJ-033 | R-CUDASUBJ-041 | CUDA body/launcher of the same capability |
| R-TRPROJ-034 | R-CUDASUBJ-032, R-TRDEV-021 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-035 | R-CUDASUBJ-044 | CUDA body/launcher of the same capability |
| R-TRPROJ-037 | R-CUDASUBJ-046 | CUDA body/launcher of the same capability |
| R-TRPROJ-039 | R-CUDASUBJ-012 | CUDA body/launcher of the same capability |
| R-TRPROJ-041 | R-CUDASUBJ-045 | CUDA body/launcher of the same capability |
| R-TRPROJ-042 | R-CUDASUBJ-034, R-TRDEV-024 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-043 | R-CUDASUBJ-017, R-TRDEV-032 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-044 | R-CUDASUBJ-025 | CUDA body/launcher of the same capability |
| R-TRPROJ-046 | R-CUDASUBJ-018 | CUDA body/launcher of the same capability |
| R-TRPROJ-047 | R-CUDASUBJ-043, R-TRDEV-025 | CUDA body/launcher of the same capability; device description of the same stage |
| R-TRPROJ-049 | R-CUDASUBJ-042 | CUDA body/launcher of the same capability |
| R-TRPROJ-051 | R-CUDASUBJ-020 | CUDA body/launcher of the same capability |
| R-TRPROJ-054 | R-CUDASUBJ-048, R-TRDEV-031 | CUDA body/launcher of the same capability; device description of the same stage |

Merged rows keep the host owner as `canonical_file`; former owners became `impl` (cuda, device description) or `shim` (PyO3, Python) with the survivor first in `ids`. Each CUDA row's `.cu`/`.cuh` is named in the survivor's notes as `kernel:`.

## Confirmed duplicates (status `duplicate`; characterise before merging)

| ID | sites | identical or divergent |
|---|---|---|
| R-CORE-006 | duplicate, divergent: core/shape.rs::c_strides (plain product, zero dim gives zero strides) vs core/pt_dump.rs::c_strides (zero dim counts as 1, saturating, matches torch); characterise before merge. | divergent |
| R-CORE-079 | duplicate, divergent: zip record writers in core/npz_writer.rs (local, central, end) and core/pt_zip.rs (record, finish; 64-byte aligned stored records with an FB extra field); same header fields, different layout; characterise before merge. | divergent |
| R-CORE-080 | duplicate, divergent: the skip-forward idiom io::copy(take(skip), sink()) at core/npz_stream.rs::Stream::read_exact_at (restarts on a backwards read), core/mat5_stream.rs::Bytes::read (refuses a backwards read), core/nifti_gzip.rs::Stream::skip and core/body.rs::fill; error texts differ per format; no shared helper. | divergent |
| R-CORE-094 | duplicate, divergent in 15-digit exact ties and non-finite input: core/py_float.rs::float_repr (half-even tie rule, refuses non-finite), sample/pyrepr.rs::float (nan/inf names, no tie rule), plan/canonical_number.rs::python_repr (no tie rule, finite only); verify agreement on ties, then keep one. | divergent |
| R-SAMP-020 | duplicate (float part): sample/pyrepr.rs::float is the second of three Python float repr sites listed at R-CORE-094; general, tuple and dict formatting here are not duplicated. | divergent |
| R-CORE-095 | duplicate, divergent: core/py_json.rs::Parser (json.loads-accepting, Error::Value) and plan/canonical_json.rs::Parser (canonical-only validator, byte offsets) each carry their own hex4, surrogate-pair, string-escape and number scanning; accept-sets differ on purpose; the writer is not duplicated. | divergent |
| R-SAMP-025 | duplicate (parser part): plan/canonical_json.rs::Parser repeats the string-escape and number scanning of core/py_json.rs::Parser (R-CORE-095) under a stricter accept-set.; canonical_number.rs holds the number token rules | divergent |
| R-CORE-021 | duplicate, divergent: nibabel io_orientation (Jacobi polar factor, axis assignment) in core/orientation.rs (io_orientation, rank-deficient raises, axes in input order, tol 1e-7) and sample/geometry.rs (polar_rank_cut, orientation, drops rank-deficient axes to None, strongest axis first, tol 3 eps); also a second Jacobi 3x3; R-SAMP-014. | divergent |
| R-SAMP-014 | duplicate (orientation part): sample/geometry.rs::{jacobi,polar_rank_cut,orientation} re-implements core/orientation.rs (R-CORE-021) with a different rank cut and axis order; spacing, origin and shift are not duplicated.; itk_grid.rs holds the SimpleITK LPS grid arithmetic (sitk_bridge.py) | divergent |
| R-KERN-046 | duplicate, divergent: kernels/philox.rs::Philox (sequential stream, counter (block, stream, index_lo, index_hi), used by masks/poisson/*) vs rng/stream.rs::Stream and rng/draw.rs (counter (block_lo, block_hi, domain, sub)); philox4x32_10 itself is single and shared; the file comment marks Philox as a duplicate of rng::draw to remove at the switch; R-SAMP-003. | divergent |
| R-KERN-018 | host refuted (one kernel math::rician::rician_magnitude shared by degrade/noise.rs rician and rician_noise and project/intensity_aug.rs); device duplicate, identical op order: cuda degrade/noise.cu ns_add mode 3 and degrade/phys/rician.cu rc_apply inline __fsqrt_rn(FA(FM(u,u),FM(v,v))) while transforms/stage.cu rician calls runtime/cplx.cuh sqrt_sum_sq. | identical (device Rician op order, eigh messages) |
| R-CUDART-007 | duplicate: runtime/common.rs::{BLOCK,aligned,u} re-implemented per module. aligned is byte-identical in nex, power_iter, noisefit; u differs: Arg::Over deferred refusal (common.rs), truncating Arg::U(v as u32) in degrade/{kart,kplan,noise,phys/mod}.rs (defect past u32::MAX), Result<Arg> with different error types in area, nex, power_iter, window; blocks differs per module (clamps, tuple vs scalar) in nufft/{ops,dcf}, masks/{budget,family}, traj, power_iter, window, transforms/resample; consolidate on runtime/common.rs. | divergent |
| R-PYAPI-091 | duplicate: profile/dicom_read.py::write_series and profile/dicom_vs_pydicom.py::write_series build the same 96-slice 256x256 pydicom fixture; measurement differs (in-process _harness bench vs fresh child per read with peak RSS); consolidate the fixture. | divergent |
| R-DEG-023 | duplicate technique, divergent: cosine-sum angle-addition tables (column table times row term) built in degrade/fields.rs::coil_miscal (std f64 sin_cos, linspace_f32 grid, 4-mode mean) and degrade/smooth.rs::smooth_field (device-matching sincos_f64, unit_axis grid, n-mode sum, unit-peak scale); device twins phys/maps.rs and phys/field.cu; characterise before merge.; crates/spectramr_io/src/backend/cuda/degrade/phys/maps.rs; fields.rs is coil_miscal | divergent |
| R-TRDEV-005 | duplicate: transforms/device/layout.rs::gather_plan rebuilds the crop_pad plan table (per-axis int32 maps, 16-byte fill per key and item, output shape rewrite) that transforms/device/crop_pad.rs::describe builds; divergent in params (4 vs 6 entries) and no affine table; the shared<S> and images helpers are repeated in layout.rs, resample.rs, resolution.rs, slice_profile.rs; R-TRPROJ-043.; host: stage/*; device batch plan: device/crop_pad.rs, device/centred_fit.rs (gather plans) | divergent |
| R-TRPROJ-043 | duplicate (device plan part): transforms/device/layout.rs::gather_plan repeats the crop_pad gather plan layout of R-TRDEV-005. | divergent |
| R-MASKCOIL-018 | duplicate (status text): the eigh failure codes NONFINITE and QL and their byte-identical messages repeat in transforms/device/compress.rs (4, 5), transforms/device/espirit.rs (1, 2) and transforms/device/whiten.rs (4, 5); code values are per stage, the message function is not shared. | identical (device Rician op order, eigh messages) |
| R-MASKCOIL-020 | duplicate (status text): see R-MASKCOIL-018; transforms/device/espirit.rs repeats the eigh NONFINITE and QL codes and messages. | identical (device Rician op order, eigh messages) |
| R-TRPROJ-012 | duplicate (status text): transforms/device/whiten.rs repeats the eigh NONFINITE and QL codes and messages of R-MASKCOIL-018. | identical (device Rician op order, eigh messages) |

## Refuted candidates

- R-DATA-026: image and physics collate share `column::pad_maps`; sequence.rs needs a map pad_maps cannot express.
- R-TRPROJ-020 (host Rician): all sites call `kernels::math::rician`; differences pinned by tests_rician_sites.rs.
- R-KERN-010 boundary: `conv/boundary.rs` maps onto `math/pad.rs::source_index`; one index rule.
- R-TRDEV-004 vs R-KERN-026: `transforms/spatial.rs` is an adapter over the kernel pad maps and gather.
- R-DEG-019 vs R-MASKCOIL-024 (SENSE): degrade/sense.rs uses `coils::sense`; one owner.
- R-CORE-096 vs R-MASKCOIL-002: masks/names.rs uses `core::names::named`.
- R-TRPROJ-014 vs R-KERN-037: kspace_scale.rs delegates to `kernels::norm::scale`.
- R-DEG-022 gamma vs R-TRDEV-006 gamma: different formulas (powf vs pow_pos); related only.
- R-DATA-015 vs R-PYAPI-045: different owners; related only.

## Left unmerged

- Stage vs kernel pairs (R-TRPROJ-047/049 vs NEX R-KERN-042/043/044; R-TRPROJ-030/032 vs NUFFT R-KERN-039/040; R-KERN-037): the stage chooses options and plans, the kernel computes; cross-referenced with `related:`.
- R-TRDEV-014 and R-TRDEV-015: host concat stages and device copies differ in contract; cross-referenced.
- PYAPI binding rows over core readers/writers and kernels (about 45): the binding adds argument mapping, the owner is in `related:`.
