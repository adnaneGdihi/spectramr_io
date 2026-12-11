//! Properties: thread-count and in-place/out-of-place bitwise equality, round trip, Parseval,
//! linearity, and argument errors.

use super::tests_ref::{noise, rel_err};
use super::{Conv, Dir, check, transform_threads};
use num_complex::Complex;

type C32 = Complex<f32>;
type C64 = Complex<f64>;

fn c32(v: &[C64]) -> Vec<C32> {
    v.iter()
        .map(|c| C32::new(c.re as f32, c.im as f32))
        .collect()
}

fn bits(v: &[C32]) -> Vec<(u32, u32)> {
    v.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect()
}

const SHAPES: &[(&[usize], &[usize])] = &[
    (&[8, 4, 17, 32], &[2, 3]),
    (&[6, 9, 10, 8], &[1, 2, 3]),
    (&[5, 33, 7], &[1]),
    (&[7, 64, 3], &[0, 2]),
    // Over 1 MiB with one leading unit and a trailing axis: the column path from 2 threads on.
    (&[1, 128, 160, 8], &[1, 2]),
    (&[1, 96, 90, 2, 8], &[1, 3]),
    // Over 1 MiB with fewer leading units than threads and nothing trailing: the per-unit
    // parallel passes (rows, slabs and column blocks, odd lengths included).
    (&[1, 64, 48, 50], &[1, 2, 3]),
    (&[1, 400, 330], &[1, 2]),
    (&[2, 40, 33, 51], &[1, 2, 3]),
];

#[test]
fn result_is_bitwise_independent_of_threads_and_of_in_place() {
    for (i, &(shape, axes)) in SHAPES.iter().enumerate() {
        let x = c32(&noise(300 + i as u64, shape.iter().product()));
        for (dir, conv) in [(Dir::Forward, Conv::Centred), (Dir::Inverse, Conv::TorchIo)] {
            let mut one = vec![C32::default(); x.len()];
            transform_threads(Some(&x), &mut one, shape, axes, dir, conv, 1).unwrap();
            for threads in [2, 3, 8, 64] {
                let mut many = vec![C32::default(); x.len()];
                transform_threads(Some(&x), &mut many, shape, axes, dir, conv, threads).unwrap();
                assert_eq!(bits(&one), bits(&many), "{shape:?} threads={threads}");
            }
            let mut inplace = x.clone();
            transform_threads(None, &mut inplace, shape, axes, dir, conv, 3).unwrap();
            assert_eq!(bits(&one), bits(&inplace), "{shape:?} in place");
        }
    }
}

#[test]
fn inverse_undoes_forward_and_energy_is_kept() {
    for (i, &(shape, axes)) in SHAPES.iter().enumerate() {
        let x = noise(400 + i as u64, shape.iter().product());
        let n_t: f64 = axes.iter().map(|&a| shape[a] as f64).product();
        for conv in [Conv::Centred, Conv::TorchIo] {
            let mut k = vec![C64::default(); x.len()];
            transform_threads(Some(&x), &mut k, shape, axes, Dir::Forward, conv, 2).unwrap();
            let e_x: f64 = x.iter().map(|c| c.norm_sqr()).sum();
            let e_k: f64 = k.iter().map(|c| c.norm_sqr()).sum();
            let gain = if conv == Conv::Centred { 1.0 } else { n_t };
            assert!(
                (e_k / (gain * e_x) - 1.0).abs() < 1e-12,
                "Parseval {shape:?} {conv:?}"
            );
            let mut back = vec![C64::default(); x.len()];
            transform_threads(Some(&k), &mut back, shape, axes, Dir::Inverse, conv, 2).unwrap();
            assert!(rel_err(&back, &x) < 1e-13, "round trip {shape:?} {conv:?}");
        }
        let x32 = c32(&x);
        let mut k = vec![C32::default(); x.len()];
        transform_threads(
            Some(&x32),
            &mut k,
            shape,
            axes,
            Dir::Forward,
            Conv::Centred,
            1,
        )
        .unwrap();
        transform_threads(None, &mut k, shape, axes, Dir::Inverse, Conv::Centred, 1).unwrap();
        let back: Vec<C64> = k
            .iter()
            .map(|c| C64::new(c.re.into(), c.im.into()))
            .collect();
        let x_r: Vec<C64> = x32
            .iter()
            .map(|c| C64::new(c.re.into(), c.im.into()))
            .collect();
        assert!(rel_err(&back, &x_r) < 2e-6, "f32 round trip {shape:?}");
    }
}

#[test]
fn transform_is_linear() {
    let (shape, axes): (&[usize], &[usize]) = (&[3, 15, 12], &[1, 2]);
    let len = shape.iter().product();
    let (x, y) = (noise(500, len), noise(501, len));
    let (a, b) = (C64::new(0.3, -1.2), C64::new(-2.0, 0.5));
    let mix: Vec<C64> = x.iter().zip(&y).map(|(p, q)| a * p + b * q).collect();
    let f = |v: &[C64]| {
        let mut o = vec![C64::default(); len];
        transform_threads(Some(v), &mut o, shape, axes, Dir::Forward, Conv::Centred, 1).unwrap();
        o
    };
    let (fx, fy) = (f(&x), f(&y));
    let want: Vec<C64> = fx.iter().zip(&fy).map(|(p, q)| a * p + b * q).collect();
    assert!(rel_err(&f(&mix), &want) < 1e-13);
}

#[test]
fn bad_shapes_and_axes_are_errors() {
    assert!(check(&[2, 3], &[0, 1], 6).is_ok());
    assert!(check(&[2, 3], &[0, 1], 7).is_err());
    assert!(check(&[2, 3], &[], 6).is_err());
    assert!(check(&[2, 3], &[1, 0], 6).is_err());
    assert!(check(&[2, 3], &[1, 1], 6).is_err());
    assert!(check(&[2, 3], &[2], 6).is_err());
    assert!(check(&[usize::MAX, 3], &[1], 6).is_err());
    let x = vec![C32::default(); 6];
    let mut short = vec![C32::default(); 5];
    let r = transform_threads(
        Some(&x),
        &mut short,
        &[2, 3],
        &[1],
        Dir::Forward,
        Conv::Centred,
        1,
    );
    assert!(r.is_err());
    // An empty array (a zero-length axis) is a no-op, not a zero-length plan.
    let mut empty: Vec<C32> = Vec::new();
    let r = transform_threads(
        None,
        &mut empty,
        &[4, 0, 3],
        &[1, 2],
        Dir::Forward,
        Conv::Centred,
        4,
    );
    assert!(r.is_ok());
}
