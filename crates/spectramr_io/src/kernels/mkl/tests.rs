use super::super::super::core::error::Error;
use super::super::super::rng::Stream;
use super::super::linalg::gram::{gram_threads as gram_dispatch, gram_threads_native};
use super::super::linalg::{C64, Planes};
use super::ffi::{self, CBWR_AUTO, CBWR_AVX2, check_pin};
use num_complex::Complex;

/// `max |G_mkl - G_native| / max |G_native|`, float64. The spike measured 0.8e-15 (144 x 361) to
/// 1.8e-15 (16 x 102400) for one whole-matrix `zherk`; this bound leaves twice that.
const GRAM_RTOL: f64 = 4e-15;

/// The dispatching Gram with the MKL backend forced on this thread.
fn gram_threads<T: super::super::math::Real>(
    x: Planes<'_, T>,
    shape: (usize, usize, usize),
    cols: std::ops::Range<usize>,
    mask: Option<&[u8]>,
    pooled: bool,
    out: &mut [C64],
    threads: usize,
) -> super::super::super::core::error::Result<usize> {
    super::super::backend::scoped(true, || {
        gram_dispatch(x, shape, cols, mask, pooled, out, threads)
    })
}

fn data(n: usize, seed: u64) -> Vec<Complex<f32>> {
    let mut z = vec![0f32; 2 * n];
    Stream::from_seed(seed).fill_normal_f32(0, &mut z).unwrap();
    z.as_chunks::<2>()
        .0
        .iter()
        .map(|p| Complex::new(p[0], p[1]))
        .collect()
}

fn rel(a: &[C64], b: &[C64]) -> f64 {
    let scale = b
        .iter()
        .map(|v| crate::kernels::math::exact::cabs(*v))
        .fold(0f64, f64::max);
    let diff = a
        .iter()
        .zip(b)
        .map(|(x, y)| crate::kernels::math::exact::cabs(x - y))
        .fold(0f64, f64::max);
    diff / scale
}

type Gram = fn(
    Planes<'_, f32>,
    (usize, usize, usize),
    std::ops::Range<usize>,
    Option<&[u8]>,
    bool,
    &mut [C64],
    usize,
) -> super::super::super::core::error::Result<usize>;

fn run(
    f: Gram,
    x: Planes<'_, f32>,
    s: (usize, usize, usize),
    m: Option<&[u8]>,
    pooled: bool,
    t: usize,
) -> Vec<C64> {
    let mats = if pooled { 1 } else { s.0 };
    let mut out = vec![C64::default(); mats * s.1 * s.1];
    f(x, s, 0..s.2, m, pooled, &mut out, t).unwrap();
    out
}

#[test]
fn mkl_gram_matches_the_hand_written_on_the_spike_shapes() {
    for (shape, seed) in [((1, 16, 102_400), 7), ((1, 144, 361), 8)] {
        let x = data(shape.0 * shape.1 * shape.2, seed);
        let want = run(
            gram_threads_native,
            Planes::Complex(&x),
            shape,
            None,
            false,
            4,
        );
        let got = run(gram_threads, Planes::Complex(&x), shape, None, false, 4);
        let r = rel(&got, &want);
        eprintln!("gram {shape:?}: max rel {r:.3e}");
        assert!(r <= GRAM_RTOL, "{shape:?}: {r:e} > {GRAM_RTOL:e}");
    }
}

#[test]
fn mkl_gram_masked_pooled_and_interleaved() {
    let (pre, c, post) = (3, 5, 9000);
    let x = data(pre * c * post, 3);
    let pairs: Vec<f32> = (0..pre)
        .flat_map(|p| {
            let x = &x;
            (0..c).flat_map(move |k| {
                let row = &x[(p * c + k) * post..(p * c + k + 1) * post];
                row.iter()
                    .map(|z| z.re)
                    .chain(row.iter().map(|z| z.im))
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let mask: Vec<u8> = (0..post).map(|q| u8::from(q % 3 != 0)).collect();
    for planes in [Planes::Complex(&x), Planes::Pairs(&pairs)] {
        for (m, pooled) in [
            (None, false),
            (Some(&mask[..]), true),
            (Some(&mask[..]), false),
        ] {
            let want = run(gram_threads_native, planes, (pre, c, post), m, pooled, 2);
            let got = run(gram_threads, planes, (pre, c, post), m, pooled, 2);
            assert!(rel(&got, &want) <= GRAM_RTOL);
        }
    }
}

#[test]
fn mkl_gram_does_not_depend_on_the_thread_count() {
    let shape = (2, 8, 20_000);
    let x = data(shape.0 * shape.1 * shape.2, 9);
    let first = run(gram_threads, Planes::Complex(&x), shape, None, false, 1);
    for t in [2, 3, 8] {
        let got = run(gram_threads, Planes::Complex(&x), shape, None, false, t);
        assert!(
            got.iter()
                .zip(&first)
                .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits())
        );
    }
}

#[test]
fn init_pins_avx2_and_the_sequential_layer() {
    let m = super::lib().expect("the mkl build opens its MKL");
    assert_eq!(m.branch(), CBWR_AVX2);
    let p: std::collections::HashMap<_, _> = super::provenance().unwrap().into_iter().collect();
    assert_eq!(p["cbwr"], "AVX2");
    assert_eq!(p["threading_layer"], "sequential");
    assert!(p["version"].contains("2025.1"), "{}", p["version"]);
}

// Planted violations: each shape the init must refuse.

#[test]
fn a_missing_pin_is_refused() {
    assert!(check_pin(CBWR_AVX2, CBWR_AVX2).is_ok());
    for other in [CBWR_AUTO, 0, 12, -1] {
        assert!(
            check_pin(other, CBWR_AVX2).is_err(),
            "branch {other} accepted"
        );
    }
    assert!(check_pin(CBWR_AUTO, CBWR_AUTO).is_ok());
    assert!(check_pin(CBWR_AVX2, CBWR_AUTO).is_err());
}

#[test]
fn a_missing_or_wrong_library_is_an_error_not_a_fallback() {
    for (path, why) in [
        ("/nonexistent/libmkl_rt.so.2", "cannot open"),
        ("", "empty"),
        ("libc.so.6", "exports no MKL_Set_Interface_Layer"),
    ] {
        let e = ffi::load(path, CBWR_AVX2)
            .err()
            .unwrap_or_else(|| panic!("{path:?} loaded"));
        assert!(e.contains(why), "{path:?}: {e}");
    }
}

#[test]
fn the_unavailable_error_is_its_own_variant() {
    let e = Error::MklUnavailable("x".into());
    assert!(matches!(e, Error::MklUnavailable(_)));
    assert_eq!(e.to_string(), "x");
}
