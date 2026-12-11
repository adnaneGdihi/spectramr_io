//! MKL DFTI centred FFTs (`fft::route` -> `mkl::dft`) against the in-crate transform, their
//! independence from the thread count, and the shapes the routing table keeps on Rust.

use super::super::backend::scoped;
use super::super::fft::{Conv, Dir, FftReal, transform_threads};
use super::super::math::Real;
use num_complex::Complex;

/// `max |y_mkl - y| / max |y|`; measured 2.4e-7 (complex64) and 4.4e-16 (complex128).
const RTOL_F32: f64 = 2e-6;
const RTOL_F64: f64 = 4e-15;

fn data<T: FftReal>(n: usize) -> Vec<Complex<T>> {
    (0..n)
        .map(|k| {
            let (a, b) = ((k as f64 * 0.37).sin(), (k as f64 * 0.11 + 1.0).cos());
            Complex::new(<T as Real>::from_f64(a), <T as Real>::from_f64(b))
        })
        .collect()
}

fn fft<T: FftReal>(
    mkl: bool,
    src: Option<&[Complex<T>]>,
    x: &mut [Complex<T>],
    shape: &[usize],
    axes: &[usize],
    dir: Dir,
    t: usize,
) {
    scoped(mkl, || {
        transform_threads(src, x, shape, axes, dir, Conv::Centred, t)
    })
    .unwrap();
}

fn rel<T: FftReal>(a: &[Complex<T>], b: &[Complex<T>]) -> f64 {
    let (mut e, mut m) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let f = |v: T| Real::to_f64(v);
        let d = Complex::new(f(x.re) - f(y.re), f(x.im) - f(y.im));
        e = e.max(d.norm());
        m = m.max(Complex::new(f(y.re), f(y.im)).norm());
    }
    e / m
}

const SHAPES: &[(&[usize], &[usize])] = &[
    (&[3, 16, 20], &[1, 2]),
    (&[2, 32, 48], &[1, 2]),
    (&[40, 64, 64], &[1, 2]),
    (&[5, 64], &[1]),
    (&[700, 96], &[1]),
    (&[64, 20], &[0, 1]),
];

fn agrees<T: FftReal>(tol: f64) {
    for &(shape, axes) in SHAPES {
        let n: usize = shape.iter().product();
        let src = data::<T>(n);
        for dir in [Dir::Forward, Dir::Inverse] {
            let (mut a, mut b) = (src.clone(), src.clone());
            fft(false, None, &mut a, shape, axes, dir, 1);
            fft(true, None, &mut b, shape, axes, dir, 1);
            let r = rel(&b, &a);
            eprintln!(
                "dfti {shape:?} {dir:?} {}-byte: rel {r:.2e}",
                size_of::<T>()
            );
            assert!(r <= tol, "{shape:?} {dir:?}: {r:.3e}");
            let mut c = vec![Complex::new(<T as Real>::ZERO, <T as Real>::ZERO); n];
            fft(true, Some(&src), &mut c, shape, axes, dir, 1);
            assert!(c == b, "{shape:?}: out-of-place differs from in-place");
            for t in [2, 3, 7] {
                let mut d = src.clone();
                fft(true, None, &mut d, shape, axes, dir, t);
                assert!(d == b, "{shape:?} {dir:?}: {t} threads differ from 1");
            }
        }
    }
}

#[test]
fn dfti_matches_the_in_crate_transform_at_any_thread_count() {
    agrees::<f32>(RTOL_F32);
    agrees::<f64>(RTOL_F64);
}

#[test]
fn shapes_outside_the_table_stay_on_rust_bitwise() {
    for (shape, axes) in [
        (&[4usize, 18, 17][..], &[1usize, 2][..]),
        (&[4, 218, 170], &[1, 2]),
        (&[2, 8, 8, 4], &[1, 2]),
        (&[2, 8, 8, 8], &[1, 2, 3]),
    ] {
        let src = data::<f32>(shape.iter().product());
        let (mut a, mut b) = (src.clone(), src.clone());
        fft(false, None, &mut a, shape, axes, Dir::Forward, 2);
        fft(true, None, &mut b, shape, axes, Dir::Forward, 2);
        assert!(a == b, "{shape:?} {axes:?} left the Rust path");
    }
}

/// Non-finite input: where the output is NaN, +Inf or -Inf, per component, must not depend on
/// the route. A NaN anywhere in a line spreads over that line's whole transform in either one.
#[test]
fn non_finite_positions_match_the_in_crate_transform() {
    let class = |v: f32| match v {
        v if v.is_nan() => 0u8,
        v if v == f32::INFINITY => 1,
        v if v == f32::NEG_INFINITY => 2,
        _ => 3,
    };
    for (shape, axes) in [(&[2usize, 16, 20][..], &[1usize, 2][..]), (&[6, 64], &[1])] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut src = data::<f32>(shape.iter().product());
            src[5] = Complex::new(bad, 0.0);
            src[src.len() - 3] = Complex::new(0.5, bad);
            for dir in [Dir::Forward, Dir::Inverse] {
                let (mut a, mut b) = (src.clone(), src.clone());
                fft(false, None, &mut a, shape, axes, dir, 1);
                fft(true, None, &mut b, shape, axes, dir, 1);
                let ka: Vec<(u8, u8)> = a.iter().map(|z| (class(z.re), class(z.im))).collect();
                let kb: Vec<(u8, u8)> = b.iter().map(|z| (class(z.re), class(z.im))).collect();
                let differ = ka.iter().zip(&kb).filter(|(x, y)| x != y).count();
                assert_eq!(
                    differ, 0,
                    "{shape:?} {bad} {dir:?}: {differ} components classed differently"
                );
            }
        }
    }
}
