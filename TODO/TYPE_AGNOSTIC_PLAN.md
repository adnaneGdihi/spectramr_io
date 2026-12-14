# Plan: a type-agnostic spectramr_io

**Goal.** Readers serve data in the element type the file declares. Transforms, degradations,
collation and the device stage run on any element type and representation without a hand-written copy
per type. A conversion happens only where the plan puts it, and is fused into a copy that happens
anyway. The flow from file to model input is planned before any I/O, stamped in provenance, checked
per arm by Bend through `plan_facts`, and enforced in the source by the compiler.

**Base.** `origin/feat/package-spectramr-io` at `410ad47`, 2026-12-11. The counts below were measured
there, over non-test sources under `crates/spectramr_io/src`. Paths are relative to that directory
unless prefixed `gan_mri:`.

**Owners.**

| Area | Agent |
|---|---|
| Design rulings | architect |
| CPU Rust | data-engineer |
| CUDA | engineer |
| Gates | gatekeeper |
| Bend models and differentials | prover (the owner applies law text, constitution Article 3) |

**Principle: extend the owners that exist, never build beside them** (non-negotiable 17). Every step
below names the module it extends.

---

## 1. Where the crate stands

| Concern | Existing owner | Gap |
|---|---|---|
| Element list | `core/dtype.rs::DType` (15 variants: `size`, `name`, `torch_name`, `int_range`, `swap_unit`, `NPY_CODES`) | It is restated by hand in `sample/array.rs` (`Data`, `elem!`, `HELD`, `plane_dtype!`, `zeros_of`) and in `core/cast_kernel.rs::by_src!`. No fp8, x87-extended, binary128, complex-half or complex-256 |
| Dispatch | `core/dtype.rs::for_dtype!` (binds `$T` over an explicit list, with an `else` arm) | Ops bypass it: `transforms/stage/intensity.rs::on_work(x, keep_f64, f32_fill, f64_fill)` at 10 sites writes every op twice |
| Arithmetic traits | `kernels/math/mod.rs::Real` (f32, f64); `kernels/math/elem.rs::Elem` (`type R: Real`, torch-exact complex ops) | Degradations ignore them: `degrade/mod.rs` `Data {Complex(&[C32]), Real(&[f32])}` with a local alias `C32 = Complex<f32>`; five `Bound` variants (`degrade/op.rs`) and five `run_*` lifts (`degrade/domain.rs`) |
| Conversion | `core/cast_kernel.rs` `Src`/`Dst`/`cast_bytes`: realign, byte-swap, optional `x*a+b`, AVX2/AVX-512 multiversioned, torch **and** numpy f16 rules; `core/convert.rs::scale_into` (NIfTI `scl_*`); `transforms/promote.rs::working` (stored → compute in one pass) | `sample/cast.rs::ToFloat` restates part of the rules |
| Precision decisions | `sample/precision.rs::PrecisionPlan` (`served`, `compute_dtype`, `casts_down_at_entry`, `check`, `provenance()`), exported by `py/precision.rs::precision_table`; exit check `collate/guard.rs` | gan_mri still decides the same things a second time in `data/precision.py`, `data/transforms/chain_precision.py` and `refuse_unnormalized_half_kspace` |
| Declarations | `plan/spec.rs` (digested `PlaneSpec`, `precision` and `rules` sections), `plan/rules.rs` | No representation targets and no declared conversions |
| Semantics | `sample/image.rs` `Domain {Image, KSpace}`, `Kind {Scalar, Label}`; `Image::new` widens uint16 to int32 | No representation. The widening is a cast on every uint16 source |
| Pair encodings | `kernels/math/pairs.rs` (planar split/join with a fused convert); `kernels/linalg::Planes` (coil k at channels 2k, 2k+1); `coils/kspace.rs::Pairing` | Three layouts with no shared name |
| CUDA (lanes L3, L9) | NVRTC sources: `float` 806, `float2` 225, `double` 287, `double2` 14; host checks reuse the CPU validator (`backend/cuda/transforms/blur.rs:38` `checks(DType::F32, …)`, branch `l9d`) | One source per element type; no coverage matrix exists yet |
| Facts → Bend → audit | gan_mri `infrastructure/validation/plan_facts/` (`ArmFacts`, `PLAN_PARTS`, `plan_bend.py`); `tests/verification/bend/<rule>_{harness,mutants}.py` | No type-plan fact |

**Concrete element tokens at `410ad47`** (each port lowers its own directory's count):

| Token | Count |
|---|---|
| `C32` (the `degrade` alias for `Complex<f32>`) | 316 |
| `as f32` | 447 |
| `DType::F32` | 143 |
| `view::<f32>` | 36 |
| `view::<f64>` | 30 |

## 2. The other sessions: what is in flight

Open PRs #1–#27 on `adnaneGdihi/spectramr_io`, plus pushed lane branches without a PR. The CPU and GPU
sessions are active in L8, L9 and L10 (pushes at 11:35–11:58 on 2026-12-11). §8's "Depends on" column
says which step waits on which lane.

| Lane | PRs / branches | Touches |
|---|---|---|
| L1 transfer | #3, #5, #6 | `py/classes`, collate, pin, NUMA |
| L2 / L6 / L10 CPU kernels | #12, #13, #26, #27; `perf/l10-cpu-base`, `l10a-cpu-degrade`, `l10b-cpu-transforms` | `kernels/{math,interp,mkl}`, `degrade/*`, `transforms/*` |
| L3 / L9 GPU | #2, #10, #25; `perf/l9a-gpu-physics`, `l9b-gpu-kspace`, `l9c-gpu-transforms`, `l9d-gpu-multiout` (moves CUDA under `backend::cuda`) | `backend/cuda/**` |
| L8 BLAS | `perf/l8-blas-cpu`, `perf/l8-cublas` | coils, ESPIRiT, CGEMM routing |
| L4 stages | #7, #8, #9, #11 | stage census, bias field, elastic, lesion |
| L5 caches | #4, #24; `perf/l5-device-items`, `l5-readahead` | read cache, device item tier |
| L7 readers, io features | #14–#21, #22, #23 | `core/reader.rs`, HDF5, NIfTI, DICOM, writers |

**Coordination rules**, proposed for `lanes/COMMON.md` (owned by the coordinator):

1. **No step rewrites a file an open lane PR touches.** T0–T2 are additive. Every port lands after the
   lane carrying that family merges.
2. **After T1 and T3 merge, new code is generic:** kernels bound on `math::Elem`, dispatch through
   `for_dtype!`, and new NVRTC sources on the T7 templates. Each ported directory is closed by the
   compiler (G1), so no lane is blocked by debt it did not write.
3. **Parity does not move.** Each port's f32/c64 cell is the code the lane merged, bitwise, so nothing
   is repinned. The host path stays L9's reference (`COMMON.md`:143).
4. **A port is a mechanical rewrite** (gan_mri non-negotiable 19). Run each touched module's tests and
   the lane's equivalence harness, including NaN/±Inf inputs (`COMMON.md`:75).

## 3. Elements: one table, `DType`

`DType` stays the one enum. It gains table columns, and one macro table generates `HELD`, `Data`,
`elem!`, `plane_dtype!`, `by_src!`, `NPY_CODES` and the CUDA type names, so nothing restates the list.
GPU-tier facts (fp8 on sm_89+, bf16 on sm_80+, the f64 rate) are **not** element columns: they come from
a runtime capability record, queried once per device and handed to the planner as a fact (§5).

New variants:

| Variant | Bytes | Meaning | torch | Arithmetic |
|---|---|---|---|---|
| `F8E4M3`, `F8E5M2` | 1 | float8 | `float8_e4m3fn` / `float8_e5m2` | none (held only) |
| `F80X` | 16 | x87 80-bit in 16 bytes: numpy `float128` on x86-64 Linux, NIfTI 1536 as numpy writes it (decoder: `core/nifti_x87.rs`) | none | none; converts to F128 losslessly, to F64 only by declaration |
| `F128` | 16 | IEEE binary128, held as `u128` bits (stable Rust has no `f128`) | none | **none** (owner, 2026-12-11: avoided); held and converted only |
| `C32` | 4 | complex half | `complex32` | none (held only) |
| `C256` | 32 | complex of F128 (NIfTI 2048) | none | none; held and converted only |

Rules:

- **Columns per variant:** `class` (bool, int, float, complex), `bits`, `mantissa_bits`, `range`,
  `torch_name`, `npy`, `cuda_name`, and `computes` (arithmetic allowed on the CPU).
- **Lossiness is derived from the columns.** A conversion is lossy when it loses range or mantissa,
  drops the imaginary part, or goes float → int. One override column covers the semantic losses
  (complex → magnitude, coil combine, arithmetic on a label map). §5 never lists lossy pairs by hand.
- **Held-only types** (fp8, f16 and bf16 on the CPU, ints, F80X) are converted at entry by
  `cast_kernel` (§4). They never reach an arithmetic kernel.
- **uint16 stops being widened.** `Image::new` serves `torch.uint16` (owner, 2026-12-11; gan_mri pins torch ≥ 2.8).
- **Byte order is fixed once, at cache fill.** That fill is already a copy, so the swap costs no extra
  pass, and data is native-endian from then on. Endian is a property of the stored block, not of the
  flow.
- The new names follow `DType`'s total-bits convention (`C64` = `Complex<f32>`). The `degrade` alias
  `C32 = Complex<f32>` is deleted in T3, so the two meanings never meet.

### 3.1 Representation, including complex as two reals

A complex value is a complex `DType`. Its **interleaved two-real form is the same bytes**, viewed as
`(…, 2)` real (`bytemuck` in Rust, `view_as_real` in torch). It is a view, never a state and never a
copy. Only planar forms are a distinct representation:

```rust
enum Repr { Real, Magnitude, Complex, Planar(PlanarLayout) }   // Complex iff dtype.class == complex
enum PlanarLayout {
    Blocks { axis: Ax },   // re block, then im block (kernels/math/pairs.rs; today's half-held layout)
    ChannelPairs,          // coil k at channels 2k (re) and 2k + 1 (im) (kernels/linalg::Planes)
}
```

Under `half`, complex is held as interleaved f16 (owner, 2026-12-11), replacing today's `Blocks`
layout; `Blocks` stays only where a model consumes `2C` channels. Moving between `Complex` and a planar
layout is a permute. The existing split/join fuses it with the
element conversion, so encoding and narrowing are one pass. **The planner picks one layout per chain
segment** and changes layout only at an entry, an exit or a declaration (law TP-4).

### 3.2 Where the semantic type lives

- **Arrays carry only what their bytes prove:** `DType` and shape.
- **The semantic spec lives in the plan only.** That is `(dtype, repr, domain, kind, axes, role,
  device)`, interned as a `Copy` `SpecId(u32)`, with axes as a fixed-size array.
- **Unrepresentable by construction:** `KSpace` admits only `Complex` or `Planar`; a narrow k-space
  type admits only a declared normalisation; `Repr::Complex` admits only a complex dtype. All three are
  constructor checks in one function, `admit`, which the Bend model mirrors (§6). There is no second
  copy of the spec on the `Image`, so nothing has to reconcile two copies at run time.

## 4. Writing an op once

**Movement and selection** (crop, pad, flip, permute, gather, stack, concat, nearest resample):

- They dispatch by **byte width** (1, 2, 4, 8, 16, 32) through the existing `*_bytes` kernels.
- That is six instantiations covering every `DType`, fp8 and F128 included.
- They never convert.

**Arithmetic:**

- Kernels are bound on the existing `kernels::math::{Real, Elem}` traits, extended where an op needs
  more. They are dispatched with `for_dtype!`, over the list in that op's stage-table row. Only listed
  cells are compiled, so the cell list is the instantiation budget.
- Kernels compute in `C ∈ {F32, F64, C64, C128}`. There is no F128 arithmetic.

**Entry conversion (held → compute):**

- It is **not** compiled into every kernel. It is one `cast_kernel` pass, fused into the first copy the
  chain makes anyway:
  - the cache fill;
  - the movement gather before the first arithmetic stage;
  - or the FFT and BLAS staging copy (MKL, cuFFT and cuBLAS need a dense compute buffer).
- NIfTI `scl_*` and DICOM rescale are the same pass's `x*a+b` (`core/convert.rs::scale_into`), declared
  and stamped, not a stage of their own.
- **This generalises `transforms/promote.rs::working`.** Fused `S ≠ C` kernel cells are added only for
  entry ops that a measurement shows to be hot.

**Exit conversion (compute → held):**

- It is fused into the collate copy.
- **Both f16 rules stay:** torch's (via f32) for the plane, and numpy's for writers (`Src::to_f16_numpy`).

**Domain adapters replace the five `Bound` variants.** A kernel declares its native `(Domain, Repr)`,
and the lifts become adapter rows the planner inserts.

**Each port deletes what it replaces, in the same PR:**

| Step | Deletes |
|---|---|
| T1 | the hand lists in `sample/array.rs` and `by_src!` |
| T3 | `on_work` and `sample/cast.rs::ToFloat` (its rules move into `cast_kernel`) |
| T4 | `Bound`, the `run_*` lifts, `degrade::{Data, DataMut, C32}` |
| T6 | `PAIR_MARKER` and the gan_mri decisions listed in §5 |

## 5. Readers and the planner

### Readers

Each reader decodes its header to one structural descriptor:

```rust
ScalarDesc { class, bits, endian, float_format: Ieee | X87Ext | Fp8E4M3 | Fp8E5M2 | Bf16 }
```

One function, `DType::of(desc)`, decides. There are no per-format code columns.

| Format | Header fields |
|---|---|
| NIfTI | `datatype`/`bitpix` (1536 → `X87Ext`) |
| HDF5 / MAT v7.3 | class, size, order; compound `{r, i}` → complex |
| DICOM | `BitsAllocated`, `PixelRepresentation` |
| NPY | `descr`, through `NPY_CODES` |
| PNG / WEBP | depth |
| NRRD, MetaImage, `.pt`, CFL | their existing `DType` sites, which move onto the descriptor |

The reader returns a borrowed `Array` in that `DType`, zero-copy from the cache block. An unknown
descriptor refuses, naming the format. It never falls back to f32.

### The planner

**`plan/types.rs::plan_types` extends `PrecisionPlan`.** The entry and exit decisions it already makes
become the first and last edges of a `TypedPlan`, and the plan is memoised per
`(entry SpecId, chain id, PlaneSpec digest)`.

**Declarations go into `PlaneSpec`,** inside the digest and validated by `plan/spec.rs`:

- a `serve` section (per-key `(domain, repr)` targets);
- declared conversions as `rules` ids.

gan_mri's `data.precision.mode` and the new serve targets resolve into this once. Under pitfall 15, the
knob is read, validated and stamped in the same PR.

**Each stage-table row carries `Cap { cls, cells, needs_axes }`**, plus `accepts`/`produces` for
Arithmetic and Adapter rows. Movement rows accept everything and produce the same spec. Label safety
and devices are derived: arithmetic on a label map is a semantic loss, and devices come from `cells`.

**What the planner decides:**

- **Lossless mismatch:** it inserts the adapter (widen, real → complex, planar ↔ complex,
  `fft2c`/`ifft2c`).
- **Lossy mismatch:** it refuses unless declared.
- **Narrow k-space:** it requires a normalisation from `NormalizationPlan` (precomputed per volume,
  never a per-item reduction). This **moves** `refuse_unnormalized_half_kspace` into the planner and
  widens it to bf16 and fp8.
- **Missing cell:** a cell absent from the capability record refuses with its name. Data never moves to
  the host (non-negotiable 9b).
- **Exit:** the exit dtype must equal the model input dtype the training precision declares.
- **Physics fields** (`role: Physics`, i.e. mask, coil maps, noise covariance) stay at compute.
- **The device lift** (`lift_on_device`) becomes the plan's last edges, which Python runs from the plan.

**gan_mri's side becomes a reader of the plan.**

- `data/precision.py::PrecisionPlan` becomes a read-only view of `precision_table`.
- The exit check is `collate/guard.rs`.
- These are deleted with the Python loader's retirement:
  - `chain_precision.py` `lift`/`narrow`;
  - `refuse_unnormalized_half_kspace`;
  - `lift_on_device`'s own decisions;
  - the Rust↔Python golden-parity test.

## 6. Bend laws: the flow keeps its type

The decision is discrete, so Bend applies (Article 10). Each law set models one Rust function.

**The law sets live in a Bend layer inside spectramr_io** (owner, 2026-12-11):

- `verification/bend/<stage>/<rule>/` holds the three files of Article 11.
- The gan_mri constitution governs it; a README there points to it until the repos split.
- `tests/test_bend_proofs.py` ports the gan_mri checks this layer needs: `--verdict` (Article 17), one
  planted mutation per law, named and rejected by that law alone (Article 16), and the layout test.
- Differentials (`tests/bend/<rule>_{harness,mutants}.py`) call the crate's own functions, so the facts
  come from the production code (Article 14).

Per-arm checking stays in gan_mri: a `type_plan` fact and plan part in `plan_facts/PLAN_PARTS` call
the spectramr_io binding, so `spectramr audit` checks **every arm's** plan. Every law set also carries
`model_is_spec` (Article 12).

**The law text is a proposal.** The owner applies it, or grants a write naming the files (Article 3).
The prover writes only `model.bend`, `PROOF.bend` and the differential.

### 6.1 `parse/header_elem`: models `DType::of(desc)`

| Law | Statement | Planted mutation (Article 16) |
|---|---|---|
| HE-1 `class_and_bits_are_kept` | for every descriptor that is not refused: `of(desc).class == desc.class`, `of(desc).bits == desc.bits`, and the float format is kept | NIfTI 1536 (`X87Ext`) → F128; uint16 → int32 |
| HE-2 `unknown_descriptor_refuses` | a descriptor outside the admitted set gives `Refused` | unknown → F32 |

### 6.2 `construct/type_plan`: models `plan/types.rs::{admit, step, plan_types}`

Model types (schematic; the prover fixes the signatures against the Rust):

```bend
type Elem is Data:
  Bool{} U8{} I8{} F8E4M3{} F8E5M2{} U16{} I16{} F16{} BF16{} U32{} I32{} F32{}
  U64{} I64{} F64{} F80X{} F128{} C32{} C64{} C128{} C256{}

type Repr is Data:
  Real{} Magnitude{} Complex{} Blocks{} ChannelPairs{}

type Dom is Data:
  Image{} KSpace{}

type Cls is Data:
  Movement{} Arithmetic{} Adapter{}

type Spec is Data:
  Spec{elem: Elem, repr: Repr, dom: Dom, physics: Bool, normalized: Bool}

type Step is Data:
  Next{out: Spec, converts: Bool}
  Refused{}
```

The capability record (the set of cells) is an **input** to the model, not a device enum. The laws are
stated over the table's attributes (`is_lossy`, `needs_normalization`, `torch_name`) as spec defs, so
adding a type changes no law.

| Law | Statement | Planted mutation |
|---|---|---|
| TP-1 `movement_preserves_spec` | a `Movement` step gives `Next{s, False}` | crop converts to F32 |
| TP-2 `adjacent_edges_agree` | on a plan that is not refused, edge k's output equals edge k+1's input (over `+List<Cap>`) | the fold drops an adapter's output |
| TP-3 `lossy_needs_declaration` | a step whose conversion `is_lossy`, absent from `decl`, gives `Refused`. Covers arithmetic on a label map | silent complex → magnitude; linear resample of a label map |
| TP-4 `conversions_only_at_declared_points` | every edge that changes element **or** layout is the entry, the exit or named in `decl`. This replaces a cast count: it admits f32-held → f64-compute → f32-exit and refuses an undeclared mid-chain change | f32 → f64 → f32 around one stage; planar ↔ complex between two kernels |
| TP-5 `kspace_is_complex` | `admit` refuses `KSpace` with `Real` or `Magnitude` | magnitude k-space admitted |
| TP-6 `narrow_kspace_needs_normalization` | `admit` refuses `KSpace`, `needs_normalization(elem)`, `normalized == False` | unnormalised f16 k-space admitted |
| TP-7 `exit_is_model_input` | the exit elem equals the declared model dtype | F128 exits |
| TP-8 `missing_cell_refuses` | an `(op, elem)` cell absent from the record gives `Refused`. Implies arithmetic only on computing types | CUDA falls back to the host |
| TP-9 `physics_fields_stay_at_compute` | `physics == True` implies the exit elem is the compute elem | coil maps narrowed to F16 |

Draft text for two laws, in the house form:

```bend
# A movement stage never changes the element type, representation or domain.
law movement_preserves_spec:
  for s: M.Spec
  {M.step(s, M.Movement{}) == M.Next{s, False{}} : M.Step}

# k-space is held as complex or as a planar complex pair, never as a real or magnitude image.
law kspace_is_complex:
  for e: M.Elem
  for p: Bool
  for n: Bool
  {M.admit(M.Spec{e, M.Magnitude{}, M.KSpace{}, p, n}) == False{} : Bool}
```

## 7. Enforcing the flow in the source and at run time

| Gate | What | When |
|---|---|---|
| G1 compiler | `Array::view`/`view_mut` become `pub(in crate::core::dtype)`, so `for_dtype!` is the only door. Deleting the `degrade::C32` alias stops the token compiling. Each ported directory gets `#![deny(clippy::as_conversions)]`, with conversions going through `cast_kernel`. NVRTC `float`/`double` (invisible to rustc) become a column of `profile/coverage_matrix.py`, a shrink-only count | T0 adds the column. Each port closes its own directory |
| G2 edge check | the executor is bound from the plan (`TypedPlan::bind() -> Chain`), so each stage runs the cell its edge names. A full spec check runs on the first item of each plan; after that, a `debug_assert` on `DType` | T5 |
| G3 provenance | typed edges, adapters, conversions with bytes moved, and backend per stage go into the item provenance and the snapshot manifest (declared vs applied); `audit` prints them | T5 |
| G4 coverage matrix | extend L9's `backend/cuda/coverage_missing.rs` (`MISSING`/`CEILING`, gate `cargo test coverage_tests --features cuda`) with the `DType` dimension; shrink-only. CUDA host checks keep reusing the CPU validators, now with the cell's `DType` | T7 |
| G5 Bend | §6 law sets, differentials and the `type_plan` plan part | T9 |

**Performance** (non-negotiable 25), measured with `rust_test_runs/perf_io` on gen9 (E5-2680 v4, AVX2)
and on P100/V100 at every step:

- per-op ms, items/s, bytes moved per chain, binary size, build time;
- f32/c64 cells bitwise identical and no slower;
- the entry-conversion change measured against today's `promote.rs`, not against an imagined cast.

**NVRTC** compiles all of an op's planned cells in one program at plan time, never per item. The cubin
is cached on disk under `/project`, keyed by `(source hash, NVRTC version, compute capability)`, and
held in a `OnceLock` as the cuFFT plan cache is.

**`audit` flags** f64 device compute on Ada (1/64 rate).

## 8. Steps

One PR each, against `feat/package-spectramr-io`.

| # | Step | Depends on | Extends | Values |
|---|---|---|---|---|
| T0 | NVRTC column in `coverage_matrix.py`; record the §1 counts | none | `profile/` | none |
| T1 | `DType` table and generator; the new variants; delete the hand lists | T0 | `core/dtype.rs`, `sample/array.rs`, `core/cast_kernel.rs` | none |
| T2 | `admit`, `SpecId`, `Repr`; `plan_types` report-only (stamps, never refuses); `serve` and declarations in `PlaneSpec`; `SpecId` in the L5 cache key | T1, L5 merged | `sample/precision.rs`, `plan/spec.rs`, `plan/rules.rs` | none |
| T3 | Port the `on_work` stages and the L4 stages onto `math::Elem` + `for_dtype!`; entry conversion through `cast_kernel`; delete `on_work`, `ToFloat` and the alias | T1, L4 + L10b merged | `transforms/*`, `transforms/promote.rs` | bitwise f32/f64 |
| T4 | Generic degradations; `Bound` lifts become adapter rows; c128 cells; delete `Bound`, `run_*`, `degrade::Data` | T3, L2b + L10a + L8-blas merged | `degrade/*` | bitwise f32/c64; f64/c128 newly pinned |
| T5 | Planner enforcing; `Cap` on every row; G2 and G3 | T2, T4 | `plan/`, `transforms/stage_table.rs`, `degrade/table.rs` | none (a plan that would change refuses) |
| T6 | Readers onto `ScalarDesc`; no uint16 widening; affine scale in the entry pass; planar layouts on `pairs.rs`/`Planes`; exit fused into the collate copy; gan_mri reads `precision_table`; delete `PAIR_MARKER` and the gan_mri decisions | T5, L1 + L7 + #22/#23 merged | `core/reader.rs`, `core/nifti.rs`, `datasets/*`, `collate/`; gan_mri `data/` | uint16 sources change dtype (values equal); `half` held bytes become interleaved and their digests are repinned once; model input unchanged |
| T7 | CUDA: NVRTC `template<typename C>` with name expressions per planned cell; disk cubin cache; G4 | T4, L9a–d + L8-cublas merged | `backend/cuda/**` | GPU within the ruled tolerance of the host |
| T8 | Close each ported directory under G1 | each port | per directory | none |
| T9 | Bend layer in spectramr_io: models, proofs, differentials, proof tests; `type_plan` plan part in gan_mri (the owner applies the law text) | T5, T6 | spectramr_io `verification/bend/`, `tests/`; gan_mri `plan_facts/` | none |

## 9. Owner decisions (2026-12-11)

1. **F128 arithmetic: avoided.** F128 and C256 are held as bits and converted; no soft-float, no
   `f128` feature.
2. **F80X:** read-only. Converts to F128 losslessly, and to F64 only by declaration.
3. **`half` complex layout:** interleaved, replacing planar `Blocks`. The held bytes change, and their
   digests are repinned once. The model input is unchanged.
4. **uint16:** served natively (gan_mri pins torch ≥ 2.8).
5. **Bend law sets:** a Bend layer inside spectramr_io (§6). Per-arm checks go through gan_mri
   `plan_facts`.
6. **Lane rules:** the §2 coordination rules were added to `lanes/COMMON.md` on 2026-12-11.
