//! `giraf`: its Gram matrix and its gradient against the lifted matrix written out, and exact
//! recovery.

use super::lifted::Penalty;
use super::nullspace::Ops as _;
use super::tests::{H, W, predictable, run, shape};
use crate::core::meta::Meta;
use crate::solvers::lowrank::dense::Dense;
use crate::solvers::space::{C32, Coils, Grid, Space};
use crate::solvers::space_cpu::CpuSpace;
use crate::solvers::tests::{C64, draw, off, wide};
use std::cmp::Ordering;

const PLANE: (usize, usize) = (9, 8);
const COILS: usize = 2;
const K: usize = 3;
const U: usize = COILS * K * K;

fn coils(items: usize) -> Coils {
    let c = shape(items, 1).coils;
    let grid = Grid {
        items,
        frames: 1,
        h: PLANE.0,
        w: PLANE.1,
    };
    Coils {
        grid,
        coils: COILS,
        ..c
    }
}

/// `(row, column, element of x, weight)` of every entry of the lifted matrix, a block of rows for
/// each weight of k-space.
fn entries(gradient: bool) -> Vec<(usize, usize, usize, f64)> {
    let (h, w) = PLANE;
    let mut all = Vec::new();
    for block in 0..if gradient { 2 } else { 1 } {
        for r in 0..h * w {
            for col in 0..U {
                let (t, coil) = (col / COILS, col % COILS);
                let (i, j) = ((r / w + t / K) % h, (r % w + t % K) % w);
                let weight = match (gradient, block) {
                    (false, _) => 1.0,
                    (_, 0) => (i as f64 - (h / 2) as f64) / h as f64,
                    _ => (j as f64 - (w / 2) as f64) / w as f64,
                };
                all.push((block * h * w + r, col, (coil * h + i) * w + j, weight));
            }
        }
    }
    all
}

/// `T(x)`, rows by `U`.
fn lifted(x: &[C32], gradient: bool) -> Vec<C64> {
    let at = entries(gradient);
    let mut t = vec![C64::default(); at.len()];
    at.iter()
        .for_each(|&(r, c, e, w)| t[r * U + c] += wide(&x[e]) * w);
    t
}

#[test]
fn the_gram_matrix_and_the_gradient_are_those_of_the_lifted_matrix() {
    let (items, len) = (2, COILS * PLANE.0 * PLANE.1);
    let s = CpuSpace::new(items, 2);
    for gradient in [false, true] {
        let mut a = Penalty::new(&s, coils(items), K, gradient, false).unwrap();
        let mut x = s.vector(len).unwrap();
        x.get_mut().unwrap().copy_from_slice(&draw(3, items * len));
        a.lift(&s, &x).unwrap();
        let gram = s.fetch(&a.gram).unwrap().unwrap();
        for (item, x) in x.get().chunks(len).enumerate() {
            let t = lifted(x, gradient);
            let want: Vec<C64> = (0..U * U)
                .map(|e| t.chunks(U).map(|r| r[e / U].conj() * r[e % U]).sum())
                .collect();
            let top = want.iter().map(|z| z.norm()).fold(0.0, f64::max);
            for (g, w) in gram[item * U * U..].iter().zip(&want) {
                assert!((g - w).norm() < 1e-6 * top, "{gradient}: {g} {w}");
            }
        }
        a.reweigh(&s, true, 0.01, 1.0).unwrap();
        let weights = s.fetch(&a.weights).unwrap().unwrap();
        // At q = 1, H = e top (G + e top)^-1.
        for item in 0..items {
            let (g, m) = (&gram[item * U * U..], &weights[item * U * U..]);
            // The matrix that was decomposed: the lower triangle, whose mirror holds its own
            // rounding of the complex64 DFTs.
            let g: Vec<C64> = (0..U * U)
                .map(|e| match (e / U).cmp(&(e % U)) {
                    Ordering::Greater => g[e],
                    Ordering::Equal => C64::new(g[e].re, 0.0),
                    Ordering::Less => g[e % U * U + e / U].conj(),
                })
                .collect();
            let unit = |r: usize, c: usize| -> C64 {
                (0..U).map(|k| g[r * U + k] * m[k * U + c]).sum::<C64>()
            };
            let shift = (C64::new(1.0, 0.0) - m[0]).inv() * unit(0, 0);
            for (e, v) in m[..U * U].iter().enumerate() {
                let one = C64::new(f64::from(u8::from(e / U == e % U)), 0.0);
                let d = unit(e / U, e % U) + (v - one) * shift;
                assert!(d.norm() < 1e-9 * shift.norm(), "{item} {e}: {d}");
            }
        }
        let mut out = s.vector(len).unwrap();
        let mut v = s.vector(len).unwrap();
        v.get_mut().unwrap().copy_from_slice(&draw(5, items * len));
        a.gradient(&s, &v, &mut out).unwrap();
        for item in 0..items {
            let v = &v.get()[item * len..][..len];
            let (t, m) = (lifted(v, gradient), &weights[item * U * U..]);
            let mut want = vec![C32::default(); len];
            let mut sum = vec![C64::default(); len];
            for (r, c, e, w) in entries(gradient) {
                let row = &t[r * U..][..U];
                let z: C64 = (0..U).map(|k| row[k] * m[k * U + c]).sum();
                sum[e] += z * w;
            }
            for (w, z) in want.iter_mut().zip(&sum) {
                *w = C32::new(z.re as f32, z.im as f32);
            }
            let e = off(&out.get()[item * len..][..len], &want);
            println!("gradient {gradient}, item {item}: {e:.1e}");
            assert!(e < 1e-5, "{e}");
        }
    }
}

/// At `p = 0` the first weights come from the decomposition, the later ones from the inverse: of one
/// matrix, down to the least shift, they are the same. An item without signal keeps the identity.
#[test]
fn the_inverse_gives_the_weights_of_the_decomposition() {
    let (items, len) = (3, COILS * PLANE.0 * PLANE.1);
    let s = CpuSpace::new(items, 2);
    let mut a = Penalty::new(&s, coils(items), K, false, false).unwrap();
    let mut x = s.vector(len).unwrap();
    let data = draw(3, 2 * len);
    x.get_mut().unwrap()[..2 * len].copy_from_slice(&data);
    a.lift(&s, &x).unwrap();
    for (e, most) in [(0.01, 1e-12), (1e-6, 1e-9)] {
        a.reweigh(&s, true, e, 1.0).unwrap();
        let want = s.fetch(&a.weights).unwrap().unwrap();
        a.reweigh(&s, false, e, 1.0).unwrap();
        let got = s.fetch(&a.weights).unwrap().unwrap();
        for (item, (got, want)) in (got.chunks(U * U).zip(want.chunks(U * U)))
            .take(2)
            .enumerate()
        {
            let size = want.iter().map(|z| z.norm()).fold(0.0, f64::max);
            let d = (got.iter().zip(want))
                .map(|(a, b)| (a - b).norm())
                .fold(0.0, f64::max);
            println!("e {e}, item {item}: {:.1e}", d / size);
            assert!(size > 0.0 && d < most * size, "{e}: {d:e} of {size:e}");
        }
        let unit = |e: usize| f64::from(u8::from(e / U == e % U));
        for (e, v) in got[2 * U * U..].iter().enumerate() {
            assert_eq!(*v, C64::new(unit(e), 0.0));
        }
    }
}

/// The sum of inverses a device takes for the other exponents, against the decomposition.
#[test]
fn the_poles_give_the_weights_of_the_decomposition() {
    let (items, len) = (2, COILS * PLANE.0 * PLANE.1);
    let s = CpuSpace::new(items, 2);
    let mut a = Penalty::new(&s, coils(items), K, false, true).unwrap();
    let mut x = s.vector(len).unwrap();
    let data = draw(3, 2 * len);
    x.get_mut().unwrap()[..2 * len].copy_from_slice(&data);
    a.lift(&s, &x).unwrap();
    a.reweigh(&s, true, 0.01, 0.5).unwrap();
    let top = s.scalars(0.0).unwrap();
    s.entry(&a.values, U - 1, &top).unwrap();
    for (e, q, most) in [(0.01, 0.5, 1e-8), (1e-3, 0.75, 1e-7), (1e-6, 0.9, 1e-6)] {
        a.reweigh(&s, false, e, q).unwrap();
        let want = s.fetch(&a.weights).unwrap().unwrap();
        let mut out = s.mat(items, U, U).unwrap();
        let (mut b, mut c) = (s.mat(items, U, U).unwrap(), s.mat(items, U, U).unwrap());
        let list = super::lifted::shifts(e, q);
        s.shifted_inverses(&(), &a.gram, &top, &list, (&mut b, &mut c), &mut out)
            .unwrap();
        let got = s.fetch(&out).unwrap().unwrap();
        let size = want.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let d = (got.iter().zip(&want))
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        println!("e {e}, q {q}: {:.1e}", d / size);
        assert!(size > 0.0 && d < most * size, "{e} {q}: {d:e} of {size:e}");
    }
}

/// Four coils from one image through 3 x 3 kernels that wrap: the lifted matrix has a null space,
/// and 45 % of the samples at random determine the rest.
#[test]
fn unsampled_values_of_a_low_rank_matrix_are_recovered() {
    let full = predictable(11);
    let keep = draw(12, H * W);
    let mask: Vec<f32> = (keep.iter())
        .map(|z| f32::from(u8::from(z.re > 0.0)))
        .collect();
    let y: Vec<C32> = (full.iter().enumerate())
        .map(|(e, v)| v * mask[e % (H * W)])
        .collect();
    let given = [
        ("kernel", Meta::Int(5)),
        ("max_iter", Meta::Int(60)),
        ("cg_iter", Meta::Int(20)),
    ];
    let (x, _) = run("giraf", (&y, &mask), &given, 2).unwrap();
    let (e, zero) = (off(&x, &full), off(&y, &full));
    println!("recovered to {e:.1e}, zero-filled {zero:.2}");
    assert!(e < 1e-3, "{e}");
    for (e, v) in x.iter().enumerate() {
        assert!(mask[e % (H * W)] == 0.0 || *v == y[e], "{e}");
    }
}
