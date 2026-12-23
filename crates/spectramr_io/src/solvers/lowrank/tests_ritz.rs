//! The refined leading eigenpairs against the full decomposition, on Gram matrices built from a
//! known spectrum.

use super::dense::Dense;
use super::ritz::{Ritz, Start, TOLERANCE};
use crate::kernels::linalg::C64;
use crate::solvers::space_cpu::CpuSpace;

const N: usize = 40;
const RANK: usize = 4;

/// Orthonormal columns from a fixed sequence, row-major.
fn unitary() -> Vec<C64> {
    let mut q: Vec<Vec<C64>> = (0..N)
        .map(|j| {
            let at = |i: usize| (1 + i * 7 + j * 13 + i * i * j) as f64;
            (0..N)
                .map(|i| C64::new(at(i).sin(), (at(i) * 0.7).cos()))
                .collect()
        })
        .collect();
    for j in 0..N {
        for i in 0..j {
            let p: C64 = q[i].iter().zip(&q[j]).map(|(a, b)| a.conj() * b).sum();
            let v = q[i].clone();
            q[j].iter_mut().zip(v).for_each(|(x, v)| *x -= p * v);
        }
        let norm = q[j].iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        q[j].iter_mut().for_each(|x| *x /= norm);
    }
    (0..N * N).map(|x| q[x % N][x / N]).collect()
}

fn gram(q: &[C64], values: &[f64]) -> Vec<C64> {
    (0..N * N)
        .map(|x| {
            let (r, c) = (x / N, x % N);
            (0..N)
                .map(|j| q[r * N + j] * values[j] * q[c * N + j].conj())
                .sum()
        })
        .collect()
}

/// Four leading values, then `rest` for the next `count`, then a floor.
fn spectrum(rest: f64, count: usize) -> Vec<f64> {
    let mut v = vec![1e-6; N];
    v[..4].copy_from_slice(&[1.0, 0.8, 0.6, 0.5]);
    v[4..4 + count].fill(rest);
    v
}

/// The projector on the last `RANK` columns of the `N x k` matrix `u`.
fn projector(u: &[C64], k: usize) -> Vec<C64> {
    (0..N * N)
        .map(|x| {
            (k - RANK..k)
                .map(|j| u[x / N * k + j] * u[x % N * k + j].conj())
                .sum()
        })
        .collect()
}

/// Item 0 has a wide gap at the cut, item 1 two values `5e-8` apart around it, item 2 a cluster at
/// the cut wider than the guard vectors. Each must end on the leading vectors; item 2 only the full
/// decomposition can.
#[test]
fn close_values_at_the_cut_still_give_the_leading_vectors() {
    let s = CpuSpace::new(3, 1);
    let q = unitary();
    let spectra = [
        spectrum(1e-3, 1),
        spectrum(0.5 * (1.0 - 1e-7), 1),
        spectrum(0.499, 30),
    ];
    let mut g = s.mat(3, N, N).unwrap();
    for (i, v) in spectra.iter().enumerate() {
        g.data[i * N * N..][..N * N].copy_from_slice(&gram(&q, v));
    }
    let mut eig = Ritz::new(&s, N, Some(RANK), false, (Start::Full, TOLERANCE)).unwrap();
    eig.run(&s, &(), &g).unwrap();
    // A small Hermitian change that couples every pair of directions.
    for i in 0..3 {
        for x in 0..N * N {
            let (r, c) = (x / N, x % N);
            let v = ((r + c) as f64 * 0.3).cos();
            let w = ((r as f64) - (c as f64)) * 0.2;
            g.data[i * N * N + x] += C64::new(v, w.sin()) * 1e-5;
        }
    }
    eig.run(&s, &(), &g).unwrap();
    assert_eq!((eig.flags.at(0), eig.flags.at(2)), (0.0, 1.0));

    let k = eig.columns();
    let mut exact = Ritz::new(&s, N, Some(RANK), true, (Start::Full, TOLERANCE)).unwrap();
    exact.run(&s, &(), &g).unwrap();
    for i in 0..3 {
        let product = |u: &[C64], k| projector(&u[i * N * k..][..N * k], k);
        let (a, b) = (
            product(&eig.u.data, k),
            product(&exact.u.data, exact.columns()),
        );
        let err = a
            .iter()
            .zip(&b)
            .map(|(a, b)| (a - b).norm_sqr())
            .sum::<f64>()
            .sqrt();
        assert!(err <= 1e-4, "item {i}: {err:e}");
    }
}

/// The gapped spectrum keeps the subspace path; the wide cluster fails three times and leaves it,
/// without taking its neighbour in the batch along.
#[test]
fn three_failures_in_a_row_end_the_subspace_path_of_that_item() {
    let s = CpuSpace::new(2, 1);
    let q = unitary();
    let mut g = s.mat(2, N, N).unwrap();
    for (i, values) in [spectrum(1e-3, 1), spectrum(0.499, 30)].iter().enumerate() {
        g.data[i * N * N..][..N * N].copy_from_slice(&gram(&q, values));
    }
    let mut eig = Ritz::new(&s, N, Some(RANK), false, (Start::Full, TOLERANCE)).unwrap();
    for _ in 0..6 {
        eig.run(&s, &(), &g).unwrap();
    }
    assert_eq!((eig.tried.at(0), eig.tried.at(1)), (5.0, 3.0));
    assert_eq!((eig.flags.at(0), eig.flags.at(1)), (0.0, 1.0));
}
