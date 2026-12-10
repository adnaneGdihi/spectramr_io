//! The kernels against a brute-force O(n^2) DFT written from the closed forms in `mod.rs`, which
//! never shifts an array: an oracle independent of the roll arithmetic under test.

use super::super::super::rng::Stream;
use super::{Conv, Dir, transform_threads};
use num_complex::Complex;
use std::f64::consts::TAU;

type C64 = Complex<f64>;

pub(super) fn noise(seed: u64, len: usize) -> Vec<C64> {
    let mut v = vec![0.0; 2 * len];
    Stream::from_seed(seed).fill_normal_f64(0, &mut v).unwrap();
    v.as_chunks::<2>()
        .0
        .iter()
        .map(|p| C64::new(p[0], p[1]))
        .collect()
}

/// The 1-D transform along `axis`, element by element.
fn dft_axis(x: &[C64], shape: &[usize], axis: usize, dir: Dir, conv: Conv) -> Vec<C64> {
    let n = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let outer = x.len() / (n * inner);
    let h = (n / 2) as i64;
    let sign = if dir == Dir::Forward { -1.0 } else { 1.0 };
    let (shift_p, shift_q, scale) = match (conv, dir) {
        (Conv::Centred, _) => (h, h, 1.0 / (n as f64).sqrt()),
        (Conv::TorchIo, Dir::Forward) => (h, 0, 1.0),
        (Conv::TorchIo, Dir::Inverse) => (0, h, 1.0 / n as f64),
        (Conv::Plain, Dir::Forward) => (0, 0, 1.0),
        (Conv::Plain, Dir::Inverse) => (0, 0, 1.0 / n as f64),
    };
    let mut y = vec![C64::new(0.0, 0.0); x.len()];
    for o in 0..outer {
        for c in 0..inner {
            for p in 0..n {
                let mut acc = C64::new(0.0, 0.0);
                for q in 0..n {
                    let e = ((p as i64 - shift_p) * (q as i64 - shift_q)).rem_euclid(n as i64);
                    let w = C64::from_polar(1.0, sign * TAU * e as f64 / n as f64);
                    acc += x[(o * n + q) * inner + c] * w;
                }
                y[(o * n + p) * inner + c] = acc * scale;
            }
        }
    }
    y
}

pub(super) fn reference(
    x: &[C64],
    shape: &[usize],
    axes: &[usize],
    dir: Dir,
    conv: Conv,
) -> Vec<C64> {
    axes.iter()
        .fold(x.to_vec(), |acc, &a| dft_axis(&acc, shape, a, dir, conv))
}

/// `max |a - b| / max |b|`.
pub(super) fn rel_err(a: &[C64], b: &[C64]) -> f64 {
    let diff = a
        .iter()
        .zip(b)
        .map(|(p, q)| crate::kernels::math::exact::cabs(p - q))
        .fold(0.0, f64::max);
    diff / b
        .iter()
        .map(|q| crate::kernels::math::exact::cabs(*q))
        .fold(f64::MIN_POSITIVE, f64::max)
}

const CASES: &[(&[usize], &[usize])] = &[
    (&[1], &[0]),
    (&[2, 3], &[0, 1]),
    (&[3, 16], &[0, 1]),
    (&[17, 31], &[0, 1]),
    (&[97], &[0]),
    (&[2, 3, 5, 4], &[2, 3]),
    (&[5, 7, 9], &[0, 1, 2]),
    (&[2, 8, 9, 10], &[1, 2, 3]),
    (&[4, 6, 5], &[1]),
    (&[4, 6, 5], &[0]),
    (&[3, 4, 5], &[0, 2]),
    (&[2, 31, 1], &[1]),
    (&[3, 70, 3], &[1]),
];

const KINDS: [(Dir, Conv); 6] = [
    (Dir::Forward, Conv::Centred),
    (Dir::Inverse, Conv::Centred),
    (Dir::Forward, Conv::TorchIo),
    (Dir::Inverse, Conv::TorchIo),
    (Dir::Forward, Conv::Plain),
    (Dir::Inverse, Conv::Plain),
];

#[test]
fn complex128_matches_the_brute_force_dft() {
    for (i, &(shape, axes)) in CASES.iter().enumerate() {
        let x = noise(100 + i as u64, shape.iter().product());
        for (dir, conv) in KINDS {
            let want = reference(&x, shape, axes, dir, conv);
            for threads in [1, 3] {
                let mut got = vec![C64::new(0.0, 0.0); x.len()];
                transform_threads(Some(&x), &mut got, shape, axes, dir, conv, threads).unwrap();
                let e = rel_err(&got, &want);
                assert!(e < 1e-12, "{shape:?} {axes:?} {dir:?} {conv:?}: {e:e}");
            }
        }
    }
}

#[test]
fn complex64_matches_the_brute_force_dft() {
    for (i, &(shape, axes)) in CASES.iter().enumerate() {
        let x = noise(200 + i as u64, shape.iter().product());
        let x32: Vec<Complex<f32>> = x
            .iter()
            .map(|c| Complex::new(c.re as f32, c.im as f32))
            .collect();
        let x_r: Vec<C64> = x32
            .iter()
            .map(|c| C64::new(c.re.into(), c.im.into()))
            .collect();
        for (dir, conv) in KINDS {
            let want = reference(&x_r, shape, axes, dir, conv);
            let mut got = x32.clone();
            transform_threads(None, &mut got, shape, axes, dir, conv, 2).unwrap();
            let got: Vec<C64> = got
                .iter()
                .map(|c| C64::new(c.re.into(), c.im.into()))
                .collect();
            let e = rel_err(&got, &want);
            assert!(e < 2e-6, "{shape:?} {axes:?} {dir:?} {conv:?}: {e:e}");
        }
    }
}
