//! The M4Raw shift estimator against a scalar reference (naive DFTs in float64), and its
//! thread-count independence. The reference follows the same formulas written as loops.

use super::super::shift::shift_kspace;
use super::register::{UPSAMPLE, group_shifts, window};
use num_complex::Complex;
use std::f64::consts::PI;

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
}

fn volume(s: usize, c: usize, h: usize, w: usize, seed: u64) -> Vec<Complex<f64>> {
    let mut st = seed;
    (0..s * c * h * w)
        .map(|_| Complex::new(lcg(&mut st), lcg(&mut st)))
        .collect()
}

fn freqs(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (i as f64 - (n / 2) as f64) / n as f64)
        .collect()
}

/// Scalar reference: the same estimate with every transform and product written as a loop.
fn reference(ref_: &[Complex<f64>], mov: &[Complex<f64>], [s, c, h, w]: [usize; 4]) -> (f64, f64) {
    let plane = h * w;
    let mut p = vec![Complex::new(0.0, 0.0); c * plane];
    for sl in 0..s {
        for ci in 0..c {
            for i in 0..plane {
                let idx = (sl * c + ci) * plane + i;
                p[ci * plane + i] += ref_[idx] * mov[idx].conj();
            }
        }
    }
    let (hc, wc) = ((h / 2) as f64, (w / 2) as f64);
    let norm = 1.0 / ((h * w) as f64).sqrt();
    let mut surface = vec![0f64; plane];
    for ci in 0..c {
        for y in 0..h {
            for x in 0..w {
                let mut acc = Complex::new(0.0, 0.0);
                for u in 0..h {
                    for v in 0..w {
                        let (q, r) = (u as f64 - hc, v as f64 - wc);
                        let (p_y, p_x) = (y as f64 - hc, x as f64 - wc);
                        let phi = 2.0 * PI * (q * p_y / h as f64 + r * p_x / w as f64);
                        acc += p[ci * plane + u * w + v] * Complex::new(phi.cos(), phi.sin());
                    }
                }
                surface[y * w + x] += crate::kernels::math::exact::cabs(acc * norm);
            }
        }
    }
    let (py, px) = argmax(&surface, w);
    let (cy, cx) = (py as f64 - hc, px as f64 - wc);
    let region = (3 * UPSAMPLE).div_ceil(2);
    let grid: Vec<f64> = (0..region)
        .map(|i| (i as f64 - (region / 2) as f64) / UPSAMPLE as f64)
        .collect();
    let (fy, fx) = (freqs(h), freqs(w));
    let mut fine = vec![0f64; region * region];
    for ci in 0..c {
        for (r, gy) in grid.iter().enumerate() {
            for (k, gx) in grid.iter().enumerate() {
                let mut acc = Complex::new(0.0, 0.0);
                for y in 0..h {
                    for x in 0..w {
                        let phi = 2.0 * PI * ((cy + gy) * fy[y] + (cx + gx) * fx[x]);
                        acc += Complex::new(phi.cos(), phi.sin()) * p[ci * plane + y * w + x];
                    }
                }
                fine[r * region + k] += crate::kernels::math::exact::cabs(acc);
            }
        }
    }
    let (my, mx) = argmax(&fine, region);
    (-(cy + grid[my]), -(cx + grid[mx]))
}

fn argmax<T: PartialOrd + Copy>(v: &[T], w: usize) -> (usize, usize) {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    (best / w, best % w)
}

#[test]
fn window_is_the_central_four_slices() {
    assert_eq!(window(4), 0..4);
    assert_eq!(window(10), 3..7);
    assert_eq!(window(2), 0..2);
    assert_eq!(window(9), 2..6);
}

#[test]
fn estimate_matches_the_scalar_reference_on_a_translated_copy() {
    let shape = [4, 2, 8, 6];
    let [s, c, h, w] = shape;
    let first = volume(s, c, h, w, 7);
    let mut moved = first.clone();
    for plane in moved.chunks_exact_mut(h * w) {
        shift_kspace(plane, (h, w), 1.5, -2.0).unwrap();
    }
    let got = group_shifts(&[first.clone(), moved.clone()], shape, 1).unwrap();
    let want = reference(&first, &moved, shape);
    assert_eq!(got[0], (0.0, 0.0));
    // Python `group_shifts` on these volumes returns exactly (1.5, -2.0): the sign and the grid.
    assert_eq!(got[1], (1.5, -2.0));
    assert!(
        (got[1].0 - want.0).abs() < 1e-9,
        "{:?} vs {:?}",
        got[1],
        want
    );
    assert!(
        (got[1].1 - want.1).abs() < 1e-9,
        "{:?} vs {:?}",
        got[1],
        want
    );
}

#[test]
fn estimate_is_independent_of_the_thread_count_bit_for_bit() {
    let shape = [4, 4, 32, 24];
    let [s, c, h, w] = shape;
    let base = volume(s, c, h, w, 11);
    let mut other = base.clone();
    for plane in other.chunks_exact_mut(h * w) {
        shift_kspace(plane, (h, w), -0.7, 3.2).unwrap();
    }
    let vols = [base, other, volume(s, c, h, w, 13)];
    let one = group_shifts(&vols, shape, 1).unwrap();
    let four = group_shifts(&vols, shape, 4).unwrap();
    for (a, b) in one.iter().zip(&four) {
        assert_eq!(a.0.to_bits(), b.0.to_bits());
        assert_eq!(a.1.to_bits(), b.1.to_bits());
    }
}

#[test]
fn a_volume_of_the_wrong_size_is_refused() {
    let v = volume(4, 1, 8, 8, 3);
    assert!(group_shifts(&[v.clone(), v[..10].to_vec()], [4, 1, 8, 8], 1).is_err());
    assert!(group_shifts::<f64>(&[], [4, 1, 8, 8], 1).is_err());
}
