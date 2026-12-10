//! Characterization: each legacy coil mode against the composable plan the owner maps it to
//! (`config/schemas/loader.py::_MODE_TO_AXES`), over input dtype, domain, odd and even coil
//! counts, slice counts and precision. A cell is "same" when both give the same dtype, shape and
//! bytes, or both refuse; the cells that differ are pinned with the reason.

use super::super::super::super::coils::kspace::Pairing;
use super::super::super::super::core::dtype::DType;
use super::super::super::super::sample::Array;
use super::super::super::super::sample::precision::{Mode, PrecisionPlan};
use super::super::coil_head::{HeadMode, apply};
use super::super::coil_head_axes::Axes;
use num_complex::Complex;

fn plan(mode: &str) -> PrecisionPlan {
    PrecisionPlan::new(Mode::parse(mode).unwrap(), None).unwrap()
}

fn input(dt: DType, c: usize, d: usize) -> Array<'static> {
    let n = c * 4 * 6 * d;
    let f = |i: usize| ((i as f64) * 0.31).sin();
    let g = |i: usize| ((i as f64) * 0.17).cos();
    let shape = [c, 4, 6, d];
    match dt {
        DType::C64 => {
            let v = (0..n)
                .map(|i| Complex::new(f(i) as f32, g(i) as f32))
                .collect();
            Array::owned(&shape, v)
        }
        DType::C128 => Array::owned(&shape, (0..n).map(|i| Complex::new(f(i), g(i))).collect()),
        DType::F32 => Array::owned(&shape, (0..n).map(|i| f(i) as f32).collect()),
        _ => Array::owned(&shape, (0..n).map(f).collect()),
    }
    .unwrap()
}

/// `(legacy mode, its plan axes)`; `svd` has none (its compression is the chain's).
fn pairs(p: Pairing) -> Vec<(&'static str, HeadMode, Axes)> {
    let plan = |c, d, ch| Axes::parse(c, d, ch, p).unwrap();
    vec![
        ("none", HeadMode::None, plan("none", "kspace", "complex")),
        (
            "flatten",
            HeadMode::Flatten,
            plan("none", "kspace", "real_interleaved"),
        ),
        (
            "magnitude",
            HeadMode::Magnitude,
            plan("rss", "source", "magnitude"),
        ),
        (
            "rss",
            HeadMode::Rss(p),
            plan("rss", "kspace", "real_interleaved"),
        ),
        (
            "rss_image",
            HeadMode::RssImage,
            plan("rss", "image", "magnitude"),
        ),
    ]
}

fn outcome(
    r: super::super::super::super::core::error::Result<Array<'static>>,
) -> Option<(DType, Vec<usize>, Vec<u8>)> {
    r.ok()
        .map(|a| (a.dtype(), a.shape().to_vec(), a.bytes().to_vec()))
}

fn differing_cells() -> Vec<String> {
    let mut out = Vec::new();
    for prec in ["single", "double"] {
        for dt in [DType::C64, DType::C128, DType::F32, DType::F64] {
            for c in [2usize, 3] {
                for d in [1usize, 2] {
                    for kspace in [true, false] {
                        for (name, legacy, p) in pairs(Pairing::SliceInterleave) {
                            let a = input(dt, c, d);
                            let pp = plan(prec);
                            let l = outcome(apply(a.clone(), legacy, kspace, &pp));
                            let q = outcome(apply(a, HeadMode::Axes(p), kspace, &pp));
                            if l != q {
                                let show = |o: &Option<(DType, Vec<usize>, Vec<u8>)>| match o {
                                    Some((t, s, _)) => format!("{}{s:?}", t.name()),
                                    None => "refused".into(),
                                };
                                let k = if kspace { "kspace" } else { "image" };
                                out.push(format!(
                                    "{name} {prec} {} C={c} D={d} {k}: legacy {} plan {}",
                                    dt.name(),
                                    show(&l),
                                    show(&q)
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

#[test]
fn legacy_modes_against_their_plans() {
    let cells = differing_cells();
    for c in &cells {
        println!("{c}");
    }
    assert_eq!(cells, EXPECTED, "the characterization table changed");
}

/// The cells where the pipelines differ (no mode is identical on every input, so none merges):
/// real input (legacy passes `none`/`flatten` through and RSSes channels; the plan joins an even C
/// into complex and refuses an odd C where it would reinterpret it); `magnitude` keeps the RSS
/// dtype where the plan casts it; an odd real C is cast before the RSS by legacy, after by the plan;
/// `rss` on image-domain data is an image RSS in legacy and a k-space RSS in the plan; legacy
/// `rss` k-space skips the plan's `float_dtype` cast of the stacked result.
const EXPECTED: &[&str] = &[
    "rss single complex64 C=2 D=1 image: legacy float32[1, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "rss single complex64 C=2 D=2 image: legacy float32[1, 4, 6, 2] plan float32[2, 4, 6, 1]",
    "rss single complex64 C=3 D=1 image: legacy float32[1, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "rss single complex64 C=3 D=2 image: legacy float32[1, 4, 6, 2] plan float32[2, 4, 6, 1]",
    "magnitude single complex128 C=2 D=1 kspace: legacy float64[1, 4, 6, 1] plan float32[1, 4, 6, 1]",
    "rss single complex128 C=2 D=1 kspace: legacy float64[2, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "magnitude single complex128 C=2 D=1 image: legacy float64[1, 4, 6, 1] plan float32[1, 4, 6, 1]",
    "rss single complex128 C=2 D=1 image: legacy float32[1, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "magnitude single complex128 C=2 D=2 kspace: legacy float64[1, 4, 6, 2] plan float32[1, 4, 6, 2]",
    "rss single complex128 C=2 D=2 kspace: legacy float64[2, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "magnitude single complex128 C=2 D=2 image: legacy float64[1, 4, 6, 2] plan float32[1, 4, 6, 2]",
    "rss single complex128 C=2 D=2 image: legacy float32[1, 4, 6, 2] plan float32[2, 4, 6, 1]",
    "magnitude single complex128 C=3 D=1 kspace: legacy float64[1, 4, 6, 1] plan float32[1, 4, 6, 1]",
    "rss single complex128 C=3 D=1 kspace: legacy float64[2, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "magnitude single complex128 C=3 D=1 image: legacy float64[1, 4, 6, 1] plan float32[1, 4, 6, 1]",
    "rss single complex128 C=3 D=1 image: legacy float32[1, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "magnitude single complex128 C=3 D=2 kspace: legacy float64[1, 4, 6, 2] plan float32[1, 4, 6, 2]",
    "rss single complex128 C=3 D=2 kspace: legacy float64[2, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "magnitude single complex128 C=3 D=2 image: legacy float64[1, 4, 6, 2] plan float32[1, 4, 6, 2]",
    "rss single complex128 C=3 D=2 image: legacy float32[1, 4, 6, 2] plan float32[2, 4, 6, 1]",
    "none single float32 C=2 D=1 kspace: legacy float32[2, 4, 6, 1] plan complex64[1, 4, 6, 1]",
    "rss single float32 C=2 D=1 kspace: legacy float32[1, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "none single float32 C=2 D=1 image: legacy float32[2, 4, 6, 1] plan complex64[1, 4, 6, 1]",
    "rss single float32 C=2 D=1 image: legacy float32[1, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "none single float32 C=2 D=2 kspace: legacy float32[2, 4, 6, 2] plan complex64[1, 4, 6, 2]",
    "rss single float32 C=2 D=2 kspace: legacy float32[1, 4, 6, 2] plan float32[2, 4, 6, 1]",
    "none single float32 C=2 D=2 image: legacy float32[2, 4, 6, 2] plan complex64[1, 4, 6, 2]",
    "rss single float32 C=2 D=2 image: legacy float32[1, 4, 6, 2] plan float32[2, 4, 6, 1]",
    "flatten single float32 C=3 D=1 kspace: legacy float32[3, 4, 6, 1] plan refused",
    "rss single float32 C=3 D=1 kspace: legacy float32[1, 4, 6, 1] plan refused",
    "rss_image single float32 C=3 D=1 kspace: legacy float32[1, 4, 6, 1] plan refused",
    "flatten single float32 C=3 D=1 image: legacy float32[3, 4, 6, 1] plan refused",
    "rss single float32 C=3 D=1 image: legacy float32[1, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "flatten single float32 C=3 D=2 kspace: legacy float32[3, 4, 6, 2] plan refused",
    "rss single float32 C=3 D=2 kspace: legacy float32[1, 4, 6, 2] plan refused",
    "rss_image single float32 C=3 D=2 kspace: legacy float32[1, 4, 6, 2] plan refused",
    "flatten single float32 C=3 D=2 image: legacy float32[3, 4, 6, 2] plan refused",
    "rss single float32 C=3 D=2 image: legacy float32[1, 4, 6, 2] plan float32[2, 4, 6, 1]",
    "none single float64 C=2 D=1 kspace: legacy float64[2, 4, 6, 1] plan complex128[1, 4, 6, 1]",
    "flatten single float64 C=2 D=1 kspace: legacy float64[2, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "rss single float64 C=2 D=1 kspace: legacy float32[1, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "none single float64 C=2 D=1 image: legacy float64[2, 4, 6, 1] plan complex128[1, 4, 6, 1]",
    "flatten single float64 C=2 D=1 image: legacy float64[2, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "rss single float64 C=2 D=1 image: legacy float32[1, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "none single float64 C=2 D=2 kspace: legacy float64[2, 4, 6, 2] plan complex128[1, 4, 6, 2]",
    "flatten single float64 C=2 D=2 kspace: legacy float64[2, 4, 6, 2] plan float32[2, 4, 6, 2]",
    "rss single float64 C=2 D=2 kspace: legacy float32[1, 4, 6, 2] plan float32[2, 4, 6, 1]",
    "none single float64 C=2 D=2 image: legacy float64[2, 4, 6, 2] plan complex128[1, 4, 6, 2]",
    "flatten single float64 C=2 D=2 image: legacy float64[2, 4, 6, 2] plan float32[2, 4, 6, 2]",
    "rss single float64 C=2 D=2 image: legacy float32[1, 4, 6, 2] plan float32[2, 4, 6, 1]",
    "flatten single float64 C=3 D=1 kspace: legacy float64[3, 4, 6, 1] plan refused",
    "magnitude single float64 C=3 D=1 kspace: legacy float32[1, 4, 6, 1] plan float32[1, 4, 6, 1]",
    "rss single float64 C=3 D=1 kspace: legacy float32[1, 4, 6, 1] plan refused",
    "rss_image single float64 C=3 D=1 kspace: legacy float32[1, 4, 6, 1] plan refused",
    "flatten single float64 C=3 D=1 image: legacy float64[3, 4, 6, 1] plan refused",
    "magnitude single float64 C=3 D=1 image: legacy float32[1, 4, 6, 1] plan float32[1, 4, 6, 1]",
    "rss single float64 C=3 D=1 image: legacy float32[1, 4, 6, 1] plan float32[2, 4, 6, 1]",
    "rss_image single float64 C=3 D=1 image: legacy float32[1, 4, 6, 1] plan float32[1, 4, 6, 1]",
    "flatten single float64 C=3 D=2 kspace: legacy float64[3, 4, 6, 2] plan refused",
    "magnitude single float64 C=3 D=2 kspace: legacy float32[1, 4, 6, 2] plan float32[1, 4, 6, 2]",
    "rss single float64 C=3 D=2 kspace: legacy float32[1, 4, 6, 2] plan refused",
    "rss_image single float64 C=3 D=2 kspace: legacy float32[1, 4, 6, 2] plan refused",
    "flatten single float64 C=3 D=2 image: legacy float64[3, 4, 6, 2] plan refused",
    "magnitude single float64 C=3 D=2 image: legacy float32[1, 4, 6, 2] plan float32[1, 4, 6, 2]",
    "rss single float64 C=3 D=2 image: legacy float32[1, 4, 6, 2] plan float32[2, 4, 6, 1]",
    "rss_image single float64 C=3 D=2 image: legacy float32[1, 4, 6, 2] plan float32[1, 4, 6, 2]",
    "magnitude double complex64 C=2 D=1 kspace: legacy float32[1, 4, 6, 1] plan float64[1, 4, 6, 1]",
    "rss double complex64 C=2 D=1 kspace: legacy float32[2, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "magnitude double complex64 C=2 D=1 image: legacy float32[1, 4, 6, 1] plan float64[1, 4, 6, 1]",
    "rss double complex64 C=2 D=1 image: legacy float64[1, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "magnitude double complex64 C=2 D=2 kspace: legacy float32[1, 4, 6, 2] plan float64[1, 4, 6, 2]",
    "rss double complex64 C=2 D=2 kspace: legacy float32[2, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "magnitude double complex64 C=2 D=2 image: legacy float32[1, 4, 6, 2] plan float64[1, 4, 6, 2]",
    "rss double complex64 C=2 D=2 image: legacy float64[1, 4, 6, 2] plan float64[2, 4, 6, 1]",
    "magnitude double complex64 C=3 D=1 kspace: legacy float32[1, 4, 6, 1] plan float64[1, 4, 6, 1]",
    "rss double complex64 C=3 D=1 kspace: legacy float32[2, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "magnitude double complex64 C=3 D=1 image: legacy float32[1, 4, 6, 1] plan float64[1, 4, 6, 1]",
    "rss double complex64 C=3 D=1 image: legacy float64[1, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "magnitude double complex64 C=3 D=2 kspace: legacy float32[1, 4, 6, 2] plan float64[1, 4, 6, 2]",
    "rss double complex64 C=3 D=2 kspace: legacy float32[2, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "magnitude double complex64 C=3 D=2 image: legacy float32[1, 4, 6, 2] plan float64[1, 4, 6, 2]",
    "rss double complex64 C=3 D=2 image: legacy float64[1, 4, 6, 2] plan float64[2, 4, 6, 1]",
    "rss double complex128 C=2 D=1 image: legacy float64[1, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "rss double complex128 C=2 D=2 image: legacy float64[1, 4, 6, 2] plan float64[2, 4, 6, 1]",
    "rss double complex128 C=3 D=1 image: legacy float64[1, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "rss double complex128 C=3 D=2 image: legacy float64[1, 4, 6, 2] plan float64[2, 4, 6, 1]",
    "none double float32 C=2 D=1 kspace: legacy float32[2, 4, 6, 1] plan complex64[1, 4, 6, 1]",
    "flatten double float32 C=2 D=1 kspace: legacy float32[2, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "rss double float32 C=2 D=1 kspace: legacy float64[1, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "none double float32 C=2 D=1 image: legacy float32[2, 4, 6, 1] plan complex64[1, 4, 6, 1]",
    "flatten double float32 C=2 D=1 image: legacy float32[2, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "rss double float32 C=2 D=1 image: legacy float64[1, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "none double float32 C=2 D=2 kspace: legacy float32[2, 4, 6, 2] plan complex64[1, 4, 6, 2]",
    "flatten double float32 C=2 D=2 kspace: legacy float32[2, 4, 6, 2] plan float64[2, 4, 6, 2]",
    "rss double float32 C=2 D=2 kspace: legacy float64[1, 4, 6, 2] plan float64[2, 4, 6, 1]",
    "none double float32 C=2 D=2 image: legacy float32[2, 4, 6, 2] plan complex64[1, 4, 6, 2]",
    "flatten double float32 C=2 D=2 image: legacy float32[2, 4, 6, 2] plan float64[2, 4, 6, 2]",
    "rss double float32 C=2 D=2 image: legacy float64[1, 4, 6, 2] plan float64[2, 4, 6, 1]",
    "flatten double float32 C=3 D=1 kspace: legacy float32[3, 4, 6, 1] plan refused",
    "magnitude double float32 C=3 D=1 kspace: legacy float64[1, 4, 6, 1] plan float64[1, 4, 6, 1]",
    "rss double float32 C=3 D=1 kspace: legacy float64[1, 4, 6, 1] plan refused",
    "rss_image double float32 C=3 D=1 kspace: legacy float64[1, 4, 6, 1] plan refused",
    "flatten double float32 C=3 D=1 image: legacy float32[3, 4, 6, 1] plan refused",
    "magnitude double float32 C=3 D=1 image: legacy float64[1, 4, 6, 1] plan float64[1, 4, 6, 1]",
    "rss double float32 C=3 D=1 image: legacy float64[1, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "rss_image double float32 C=3 D=1 image: legacy float64[1, 4, 6, 1] plan float64[1, 4, 6, 1]",
    "flatten double float32 C=3 D=2 kspace: legacy float32[3, 4, 6, 2] plan refused",
    "magnitude double float32 C=3 D=2 kspace: legacy float64[1, 4, 6, 2] plan float64[1, 4, 6, 2]",
    "rss double float32 C=3 D=2 kspace: legacy float64[1, 4, 6, 2] plan refused",
    "rss_image double float32 C=3 D=2 kspace: legacy float64[1, 4, 6, 2] plan refused",
    "flatten double float32 C=3 D=2 image: legacy float32[3, 4, 6, 2] plan refused",
    "magnitude double float32 C=3 D=2 image: legacy float64[1, 4, 6, 2] plan float64[1, 4, 6, 2]",
    "rss double float32 C=3 D=2 image: legacy float64[1, 4, 6, 2] plan float64[2, 4, 6, 1]",
    "rss_image double float32 C=3 D=2 image: legacy float64[1, 4, 6, 2] plan float64[1, 4, 6, 2]",
    "none double float64 C=2 D=1 kspace: legacy float64[2, 4, 6, 1] plan complex128[1, 4, 6, 1]",
    "rss double float64 C=2 D=1 kspace: legacy float64[1, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "none double float64 C=2 D=1 image: legacy float64[2, 4, 6, 1] plan complex128[1, 4, 6, 1]",
    "rss double float64 C=2 D=1 image: legacy float64[1, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "none double float64 C=2 D=2 kspace: legacy float64[2, 4, 6, 2] plan complex128[1, 4, 6, 2]",
    "rss double float64 C=2 D=2 kspace: legacy float64[1, 4, 6, 2] plan float64[2, 4, 6, 1]",
    "none double float64 C=2 D=2 image: legacy float64[2, 4, 6, 2] plan complex128[1, 4, 6, 2]",
    "rss double float64 C=2 D=2 image: legacy float64[1, 4, 6, 2] plan float64[2, 4, 6, 1]",
    "flatten double float64 C=3 D=1 kspace: legacy float64[3, 4, 6, 1] plan refused",
    "rss double float64 C=3 D=1 kspace: legacy float64[1, 4, 6, 1] plan refused",
    "rss_image double float64 C=3 D=1 kspace: legacy float64[1, 4, 6, 1] plan refused",
    "flatten double float64 C=3 D=1 image: legacy float64[3, 4, 6, 1] plan refused",
    "rss double float64 C=3 D=1 image: legacy float64[1, 4, 6, 1] plan float64[2, 4, 6, 1]",
    "flatten double float64 C=3 D=2 kspace: legacy float64[3, 4, 6, 2] plan refused",
    "rss double float64 C=3 D=2 kspace: legacy float64[1, 4, 6, 2] plan refused",
    "rss_image double float64 C=3 D=2 kspace: legacy float64[1, 4, 6, 2] plan refused",
    "flatten double float64 C=3 D=2 image: legacy float64[3, 4, 6, 2] plan refused",
    "rss double float64 C=3 D=2 image: legacy float64[1, 4, 6, 2] plan float64[2, 4, 6, 1]",
];
