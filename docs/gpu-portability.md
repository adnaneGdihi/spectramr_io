# AMD and Intel GPUs

The device stage runs on NVIDIA GPUs only. Every wheel, and every Python entry, refuses anything else:
`gpu.init()` names a ROCm build of torch, which also calls its device `cuda`, and raises.

The `hip` cargo feature is the groundwork for the other two vendors. It is in no wheel and has no Python
binding, because no AMD or Intel GPU has run it. This page says what was checked, and what is still needed
before it can be offered.

## How it fits together

`backend/cuda/runtime/driver.rs` lists every driver call the launchers make, as the trait `Driver`.
`driver_cuda.rs` answers them through cudarc and is the default. `backend/hip/` answers them through HIP, whose
API follows CUDA's. The kernels, launchers, module cache and argument checks are shared.

- **AMD**: ROCm's `libamdhip64` and `libhiprtc`, with hipFFT for cuFFT and rocBLAS for cuBLAS.
- **Intel**: chipStar's `libCHIP`, which gives the HIP API over Level Zero and OpenCL. There is no FFT or BLAS
  library for it here, so a transform or a GEMM raises.

`backend::hip::open(&Paths)` takes absolute library paths and must come before any CUDA call. A library or
symbol that is missing raises. Nothing falls back to CUDA or to the host. The kernel cache holds CUDA modules
only, so a compile with a cache directory set raises too.

`backend/hip/prelude.cuh` goes before each kernel source:

- **Warps.** The kernels assume 32 lanes. AMD's data-centre GPUs run waves of 64, and HIP shuffles and votes
  over the whole wave. The prelude runs each wave as two warps of 32.
- **Rounding.** AMD compiles with CUDA's float rules: no contraction, rounded float32 division and square root,
  subnormals kept.
- **SPIR-V.** It has no 128-bit integer, so the prelude brings a two-word one. chipStar gives `sqrt(float)` the
  double overload unless `<math.h>` is included, and `__dsqrt_rn` depends on the OpenCL library's own square
  root, so the prelude settles both.
- **Argument widths.** HIP 7.2 cannot report a kernel's parameters. A table compiled into each module gives
  their count and sizes, and a launch that disagrees raises as it does on CUDA.

## Compile report

`src/backend/cuda` has 163 `.cu` files, which make 65 modules. HIP 7.2.4, chipStar at commit 9db11aa9.

| target | sources alone | with the prelude and three edited kernel files |
|---|---|---|
| AMD gfx90a (MI200) | 57 of 65 | 65 |
| AMD gfx942 (MI300) | 57 of 65 | 65 |
| AMD gfx908, gfx950, gfx1100 | not run | 65 |
| SPIR-V (chipStar) | 54 of 65 | 64, all but `subject` |

Of the 163 files, 98 are only in modules that compile unchanged for AMD, 10 are shared between modules that do
and do not, and 55 are only in modules that do not. The cause is in 11 of them:

| files | why AMD refuses them |
|---|---|
| `runtime/warp.cu`, `eigh_jacobi.cu`, `transforms/reduce.cu`, `subject/foreground.cu`, `subject/crop_pad_stat.cu`, `subject/coils/{compress,espirit,espirit_back,espirit_inv,espirit_td}.cu` | a 32-bit warp mask, where a wave of 64 needs 64 bits |
| `window/window.cu` | PTX assembly for the float16 conversions |

`runtime/warp.cu` also reads its lane number from PTX, which AMD's compiler reports only once the masks are
fixed. SPIR-V refuses the 128-bit integer of `runtime/hypot64.cu` as well, and chipStar has no `__activemask`.
The `subject` module still fails there: `subject/acquired.cu` and `subject/rep.cu` read through a `volatile`
pointer, which becomes the SPIR-V extension `SPV_INTEL_cache_controls`, and chipStar does not enable it. With
the extension enabled by hand the module compiles.

The three edited files are `warp.cu`, `window.cu` and `hypot64.cu`. Each edit sits behind a macro that CUDA does
not define, and `cubins.txt` is unchanged.

## What was checked

| | AMD | Intel |
|---|---|---|
| kernels compile | yes, all 65 modules | 64 of 65, to SPIR-V |
| kernels run | **no** | **not on a GPU**: on a CPU, through chipStar and pocl |
| hipFFT, rocBLAS | symbols and signatures only | none |
| speed | no | no |

On the CPU runtime, at 32 and at 64 lanes a subgroup: the warp operations, the warp-combined atomics, a warp
barrier, `hypot64_cr` against the host bit for bit, the Jacobi eigendecomposition, and the 20 tests of
`cuda/masks`, which hold the device's masks to the host's.

## Known problems

- **Intel gives wrong numbers without an error where lanes part ways.** OpenCL leaves a subgroup operation
  undefined when some lanes skip it, and CUDA does not. On pocl the Jacobi eigendecomposition of a batch that
  does not fill its block returns zeros. A partial warp in `warp_add` is the same case. Each kernel in the
  table above has to be checked, or rewritten, before Intel is offered.
- **`sin`, `exp`, `log` and their kind differ from CUDA's in the last bits** where a kernel calls the vendor's.
  Draws are not affected: they use the crate's own functions.
- **Undefined casts and shifts** (a float beyond the integer's range, a shift past the width) may differ. The
  kernels were not searched for them.
- **pocl 7.2's default work-group method breaks the Jacobi loop.** Set `POCL_WORK_GROUP_METHOD=cbs`.
- SCALE, which compiles CUDA for AMD directly, was not tried: downloading it accepts its licence, and the free
  one covers non-commercial use only.

## Running the checks

No GPU is needed to compile. CI does this for gfx90a and gfx942:

```bash
micromamba create -p /path/hip -c conda-forge hip-runtime-amd=7.2.4
SPECTRAMR_HIPRTC=/path/hip/lib/libhiprtc.so \
  cargo test --no-default-features --features hip --lib hip::
```

`SPECTRAMR_HIP_TARGETS=gfx950,gfx1100` picks other GPUs. With an AMD GPU, naming the runtime sends the device
tests to it. This is the first thing to run on real hardware:

```bash
SPECTRAMR_HIP=/opt/rocm/lib/libamdhip64.so SPECTRAMR_HIPRTC=/opt/rocm/lib/libhiprtc.so \
  cargo test --no-default-features --features hip --lib -- --test-threads=1 hip:: cuda::masks
```

Before AMD can be offered: those tests on a data-centre GPU, the Python device tests on a ROCm torch, a binding
that opens the libraries torch has mapped, and a record of the bounds that the vendor's `sin` and `exp` need.
