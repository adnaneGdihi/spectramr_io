//! Every CUDA kernel module also compiles as HIP. hipRTC needs no GPU, so this runs in CI on a
//! machine without one. It shows that the kernels compile, not that they run: the device tests do
//! that where `SPECTRAMR_HIP` names a runtime with a device.
//!
//! `SPECTRAMR_HIPRTC` is hipRTC's library and must be set. `SPECTRAMR_HIP_TARGETS` replaces the
//! data-centre ISAs (MI200 and MI300 series) with others, or with `spirv` for chipStar.

use super::rtc::{Rtc, Target};
use crate::backend::cuda::modules;
use crate::backend::cuda::runtime::rt::Module;

const DATA_CENTRE: &str = "gfx90a,gfx942";

fn rtc() -> Rtc {
    let path = std::env::var_os("SPECTRAMR_HIPRTC")
        .expect("set SPECTRAMR_HIPRTC (libhiprtc.so, or chipStar's libCHIP.so) for this gate");
    Rtc::open(path.as_ref()).unwrap_or_else(|e| panic!("{e}"))
}

fn targets() -> Vec<String> {
    let of = std::env::var("SPECTRAMR_HIP_TARGETS").unwrap_or_else(|_| DATA_CENTRE.into());
    of.split(',').map(String::from).collect()
}

fn target(name: &str) -> Target<'_> {
    if name == "spirv" {
        Target::Spirv
    } else {
        Target::Gfx(name)
    }
}

#[test]
fn every_module_compiles_as_hip() {
    let r = rtc();
    let mut bad = Vec::new();
    for name in targets() {
        for m in modules() {
            if let Err(e) = r.compile(m, &target(&name)) {
                bad.push(format!("{} for {name}: {e}", m.name));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// What the gate must catch: PTX in a kernel, and a kernel missing from its module's list.
#[test]
fn ptx_and_a_missing_kernel_go_red() {
    let (r, names) = (rtc(), targets());
    let red = |source, kernels| {
        let m = Module {
            name: "planted.cu",
            source,
            kernels,
        };
        let e = r.compile(&m, &target(&names[0])).unwrap_err().to_string();
        assert!(e.contains("planted.cu"), "{e}");
    };
    red(
        "extern \"C\" __global__ void k(unsigned* o) { asm(\"mov.u32 %0, %%laneid;\" : \"=r\"(o[0])); }\n",
        &["k"],
    );
    red(
        "extern \"C\" __global__ void k(unsigned* o) { o[0] = 1; }\n",
        &["absent"],
    );
}

/// Without the prelude's warps, HIP refuses the 32-bit masks (AMD's headers only).
#[test]
fn a_32_bit_mask_needs_the_prelude() {
    let (r, names) = (rtc(), targets());
    if names[0] == "spirv" {
        return;
    }
    let src = "extern \"C\" __global__ void k(int* o) { o[0] = __shfl_down_sync(0xffffffffu, o[1], 1); }\n";
    let t = target(&names[0]);
    let e = r.build("planted.cu", src, &t).unwrap_err().to_string();
    assert!(e.contains("64-bit integer"), "{e}");
    let m = Module {
        name: "planted.cu",
        source: src,
        kernels: &["k"],
    };
    r.compile(&m, &t).unwrap();
}

/// CUDA's `sqrt(float)` is a float. A header set that lacks the overload still compiles, in double.
#[test]
fn float_math_stays_in_float32() {
    let (r, mut src) = (rtc(), String::from(IS_FLOAT));
    for f in ONE_ARG.split(' ') {
        src.push_str(&format!("IS_FLOAT({f}(1.0f), \"{f}\")\n"));
    }
    for f in TWO_ARGS.split(' ') {
        src.push_str(&format!("IS_FLOAT({f}(1.0f, 1.0f), \"{f}\")\n"));
    }
    let m = Module {
        name: "float_math.cu",
        source: src.leak(),
        kernels: &["k"],
    };
    for name in targets() {
        r.compile(&m, &target(&name)).unwrap();
    }
}

const ONE_ARG: &str = "sqrt fabs exp log sin cos floor ceil rint round acos sinh expm1 log1p";
const TWO_ARGS: &str = "fmin fmax min max pow atan2 hypot fmod copysign nextafter";
const IS_FLOAT: &str = "template <typename T> struct is_f { static constexpr bool v = false; };
template <> struct is_f<float> { static constexpr bool v = true; };
#define IS_FLOAT(e, name) static_assert(is_f<decltype(e)>::v, name);
extern \"C\" __global__ void k(float* o) { o[0] = 1.0f; }
";
