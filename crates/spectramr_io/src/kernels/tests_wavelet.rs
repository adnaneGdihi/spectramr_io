//! The filter bank against what it must be: orthonormal, blind to constants and (db4) to cubics in
//! its details, `haar::plane` for `haar`. pywt and gan_mri's transform are held in
//! `tests/test_solvers.py`.

use super::*;
use crate::kernels::haar;
use crate::rng::Stream;

fn draw(n: usize) -> Vec<C32> {
    let mut v = vec![0f32; 2 * n];
    (Stream::from_owner_seed(3).fill_normal_f32(0, &mut v)).unwrap();
    v.as_chunks::<2>()
        .0
        .iter()
        .map(|p| C32::new(p[0], p[1]))
        .collect()
}

fn gap(a: &[C32], b: &[C32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f32::max)
}

fn inner(a: &[C32], b: &[C32]) -> Complex<f64> {
    let wide = |z: &C32| Complex::new(f64::from(z.re), f64::from(z.im));
    a.iter().zip(b).map(|(a, b)| wide(a).conj() * wide(b)).sum()
}

#[test]
fn every_bank_is_orthonormal_and_its_inverse_is_its_adjoint() {
    for name in names() {
        for (h, w, levels) in [(16, 32, 2), (8, 8, 3), (48, 16, 4), (6, 2, 1)] {
            let bank = Bank::new(name, levels).unwrap();
            let (x, y) = (draw(h * w), draw(2 * h * w)[h * w..].to_vec());
            let mut tmp = vec![C32::default(); h * w];
            let (mut fx, mut iy) = (x.clone(), y.clone());
            bank.plane(&mut fx, (h, w), false, &mut tmp, 1);
            bank.plane(&mut iy, (h, w), true, &mut tmp, 1);
            let (l, r) = (inner(&fx, &y), inner(&x, &iy));
            assert!(
                (l - r).norm() < 1e-4,
                "{name} {h}x{w}: <Px,y> {l} <x,P^H y> {r}"
            );
            let (e, f) = (inner(&x, &x).re, inner(&fx, &fx).re);
            assert!((e - f).abs() < 1e-6 * e, "{name}: energy {e} -> {f}");
            bank.plane(&mut fx, (h, w), true, &mut tmp, 1);
            assert!(gap(&fx, &x) < 2e-6, "{name}: round trip");
        }
    }
}

#[test]
fn haar_is_the_haar_kernel() {
    let (h, w) = (16, 24);
    let (mut a, mut tmp) = (draw(h * w), vec![C32::default(); h * w]);
    let mut b = a.clone();
    Bank::new("haar", 3)
        .unwrap()
        .plane(&mut a, (h, w), false, &mut tmp, 1);
    haar::plane(&mut b, h, w, 3, false);
    assert!(gap(&a, &b) < 1e-6);
}

#[test]
fn the_details_of_a_cubic_vanish_away_from_the_wrap_and_a_constant_is_all_coarse() {
    let (h, w) = (4, 64);
    let mut tmp = vec![C32::default(); h * w];
    // db4 has four vanishing moments: along W the high band of a cubic is 0 inside.
    let bank = Bank::new("db4", 1).unwrap();
    let cubic = |j: usize| ((j as f32 - 30.0) / 32.0).powi(3);
    let mut line: Vec<C32> = vec![C32::default(); 64];
    analyse_line(&bank, &(0..64).map(cubic).collect::<Vec<_>>(), &mut line);
    let inside = line[32 + 4..64 - 4]
        .iter()
        .map(|z| z.norm())
        .fold(0.0, f32::max);
    assert!(inside < 1e-6, "{inside}");
    let bank = Bank::new("db2", 1).unwrap();
    let mut flat = vec![C32::new(1.5, -0.5); h * w];
    bank.plane(&mut flat, (h, w), false, &mut tmp, 1);
    for (e, z) in flat.iter().enumerate() {
        let coarse = e / w < 2 && e % w < 32;
        let want = if coarse {
            C32::new(3.0, -1.0)
        } else {
            C32::default()
        };
        assert!((z - want).norm() < 1e-6, "element {e}: {z}");
    }
}

/// One level along a row, through `plane` on a plane that repeats it: the column step then only
/// scales the low rows by sqrt(2).
fn analyse_line(bank: &Bank, x: &[f32], out: &mut [C32]) {
    let (h, w) = (8, x.len());
    let mut p: Vec<C32> = (0..h * w).map(|e| C32::new(x[e % w], 0.0)).collect();
    bank.plane(&mut p, (h, w), false, &mut vec![C32::default(); h * w], 1);
    for (o, z) in out.iter_mut().zip(&p) {
        *o = z / 2f32.sqrt();
    }
}

#[test]
fn a_shape_the_bank_cannot_split_is_refused() {
    let bank = Bank::new("db4", 3).unwrap();
    assert_eq!(bank.coarse(64, 32).unwrap(), (8, 4));
    for (h, w) in [(60, 64), (64, 12), (0, 64)] {
        assert!(bank.coarse(h, w).is_err(), "{h}x{w}");
    }
    assert!(Bank::new("db3", 1).is_err() && Bank::new("haar", 0).is_err());
    assert!(Bank::new("haar", 70).unwrap().coarse(64, 64).is_err());
}

/// The definition in the module's head, one sum per output, on a row or a column of `n`.
fn level(b: &Bank, at: impl Fn(usize) -> C32, n: usize, inverse: bool) -> Vec<C32> {
    let (half, taps) = (n / 2, b.len());
    let mut out = vec![C32::default(); n];
    for (j, o) in out.iter_mut().enumerate() {
        if inverse {
            let (t0, k) = synth_at(j, taps, half);
            for s in 0..taps / 2 {
                let k = (k + half * taps - s) % half;
                *o += at(k) * b.low[t0 + 2 * s];
                *o += at(half + k) * b.high[t0 + 2 * s];
            }
        } else {
            let f = if j < half { &b.low } else { &b.high };
            for (t, c) in f.iter().enumerate() {
                *o += at((2 * (j % half) + t + n * taps + 1 - taps / 2) % n) * c;
            }
        }
    }
    out
}

#[test]
fn the_shifted_mixes_are_the_definition_bit_for_bit_on_any_thread_count() {
    let bits = |v: &[C32]| -> Vec<(u32, u32)> {
        v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
    };
    for name in names() {
        for (h, w, levels) in [(96, 160, 3), (8, 8, 3), (2, 6, 1), (64, 2, 1)] {
            for inverse in [false, true] {
                let bank = Bank::new(name, levels).unwrap();
                let x = draw(h * w);
                let mut want = x.clone();
                for l in 0..levels {
                    let l = if inverse { levels - 1 - l } else { l };
                    let (rows, cols) = (h >> l, w >> l);
                    for across in [inverse, !inverse] {
                        let src = want.clone();
                        let (lines, n) = if across { (rows, cols) } else { (cols, rows) };
                        let at = |i: usize, e: usize| if across { i * w + e } else { e * w + i };
                        for i in 0..lines {
                            let out = level(&bank, |e| src[at(i, e)], n, inverse);
                            (0..n).for_each(|e| want[at(i, e)] = out[e]);
                        }
                    }
                }
                for threads in [1, 3] {
                    let (mut y, mut tmp) = (x.clone(), vec![C32::default(); h * w]);
                    bank.plane(&mut y, (h, w), inverse, &mut tmp, threads);
                    assert!(
                        bits(&y) == bits(&want),
                        "{name} {h}x{w} {inverse} {threads}"
                    );
                }
            }
        }
    }
}
