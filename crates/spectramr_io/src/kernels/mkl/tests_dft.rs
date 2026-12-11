//! MKL DFTI centred FFTs (`mkl::dft`, called directly so every shape is covered) against the
//! in-crate transform, their independence from the thread count, and the routing table: listed
//! shapes reach DFTI through `fft::transform_threads`, unlisted ones stay on Rust.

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

/// `mkl`: DFTI directly on the trailing `axes`; else the in-crate transform.
fn fft<T: FftReal>(
    mkl: bool,
    src: Option<&[Complex<T>]>,
    x: &mut [Complex<T>],
    shape: &[usize],
    axes: &[usize],
    dir: Dir,
    t: usize,
) {
    if mkl {
        super::dft::centred(src, x, &shape[axes[0]..], dir, t).unwrap();
    } else {
        routed(false, src, x, shape, axes, dir, t);
    }
}

/// The production dispatcher with the backend forced.
fn routed<T: FftReal>(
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
        routed(false, None, &mut a, shape, axes, Dir::Forward, 2);
        routed(true, None, &mut b, shape, axes, Dir::Forward, 2);
        assert!(a == b, "{shape:?} {axes:?} left the Rust path");
    }
}

#[test]
fn listed_shapes_reach_dfti_through_the_dispatcher() {
    for (shape, axes) in [
        (&[2usize, 128, 128][..], &[1usize, 2][..]),
        (&[3, 640, 368], &[1, 2]),
        (&[5, 182], &[1]),
    ] {
        let src = data::<f32>(shape.iter().product());
        let (mut a, mut b, mut r) = (src.clone(), src.clone(), src.clone());
        routed(true, None, &mut a, shape, axes, Dir::Forward, 3);
        fft(true, None, &mut b, shape, axes, Dir::Forward, 3);
        fft(false, None, &mut r, shape, axes, Dir::Forward, 3);
        assert!(a == b, "{shape:?} did not take the DFTI route");
        assert!(
            a != r,
            "{shape:?}: DFTI and Rust agree bitwise, so the check proves nothing"
        );
    }
}

/// Non-finite input: which complex outputs are non-finite must not depend on the route (a NaN
/// or Inf anywhere in a plane reaches every output of that plane in either one). Which component
/// carries it, and NaN versus Inf, may differ: an algorithm that skips trivial twiddles keeps the
/// real and imaginary parts apart where a full complex multiply mixes them (measured: 304 of 640
/// outputs differ by component class on a 16x20 plane).
#[test]
fn non_finite_positions_match_the_in_crate_transform() {
    let bad_at = |z: &Complex<f32>| !(z.re.is_finite() && z.im.is_finite());
    for (shape, axes) in [(&[2usize, 16, 20][..], &[1usize, 2][..]), (&[6, 64], &[1])] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut src = data::<f32>(shape.iter().product());
            src[5] = Complex::new(bad, 0.0);
            let last = src.len() - 3;
            src[last] = Complex::new(0.5, bad);
            for dir in [Dir::Forward, Dir::Inverse] {
                let (mut a, mut b) = (src.clone(), src.clone());
                fft(false, None, &mut a, shape, axes, dir, 1);
                fft(true, None, &mut b, shape, axes, dir, 1);
                let ka: Vec<bool> = a.iter().map(bad_at).collect();
                let kb: Vec<bool> = b.iter().map(bad_at).collect();
                let differ = ka.iter().zip(&kb).filter(|(x, y)| x != y).count();
                assert_eq!(
                    differ, 0,
                    "{shape:?} {bad} {dir:?}: {differ} outputs differ"
                );
                // The untouched planes or lines stay finite in both.
                let unit: usize = shape[axes[0]..].iter().product();
                let hit = ka.chunks(unit).filter(|c| c.iter().any(|&x| x)).count();
                assert_eq!(hit, 2, "{shape:?} {bad} {dir:?}: {hit} units non-finite");
            }
        }
    }
}
