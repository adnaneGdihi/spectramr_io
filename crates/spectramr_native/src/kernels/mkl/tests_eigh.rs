//! MKL `zheevd` against the hand-written `Eigh`, at measured tolerances.

use super::super::super::rng::Stream;
use super::super::linalg::gram::gram_threads_native;
use super::super::linalg::{C64, Eigh, Planes};
use super::eigh::eigh;
use num_complex::Complex;

/// `max |lambda_mkl - lambda| / max |lambda|`. Spike: 2.4e-15 at 576, 2.0e-15 at 144.
const LAMBDA_RTOL: f64 = 5e-15;
/// `1 - |<v_mkl, v>|` of the leading eigenvector. Spike: 0 at 576, 7.8e-16 at 144.
const TOPVEC_TOL: f64 = 4e-15;
/// `max |P_mkl - P|` of the projector on the leading `RANK` vectors (what ESPIRiT keeps); measured
/// in this PR: 7.8e-16 at 576, 1.6e-15 at 144.
const PROJ_TOL: f64 = 4e-15;
const RANK: usize = 40;

pub(super) fn data(n: usize, seed: u64) -> Vec<Complex<f32>> {
    let mut z = vec![0f32; 2 * n];
    Stream::from_seed(seed).fill_normal_f32(0, &mut z).unwrap();
    z.as_chunks::<2>()
        .0
        .iter()
        .map(|p| Complex::new(p[0], p[1]))
        .collect()
}

/// A calibration-like `n x n` Gram: rank `RANK` signal over a weak full-rank floor.
fn gram(n: usize, seed: u64) -> Vec<C64> {
    let cols = 2 * n;
    let (a, b) = (data(n * RANK, seed), data(RANK * cols, seed + 1));
    let noise = data(n * cols, seed + 2);
    let x: Vec<Complex<f32>> = (0..n * cols)
        .map(|t| {
            let (i, q) = (t / cols, t % cols);
            let s: Complex<f32> = (0..RANK).map(|r| a[i * RANK + r] * b[r * cols + q]).sum();
            s + noise[t] * 1e-3
        })
        .collect();
    let mut g = vec![C64::default(); n * n];
    gram_threads_native(
        Planes::Complex(&x),
        (1, n, cols),
        0..cols,
        None,
        false,
        &mut g,
        8,
    )
    .unwrap();
    g
}

fn projector(v: &[C64], n: usize) -> Vec<C64> {
    (0..n * n)
        .map(|t| {
            let (i, j) = (t / n, t % n);
            (n - RANK..n)
                .map(|c| v[i * n + c] * v[j * n + c].conj())
                .sum()
        })
        .collect()
}

#[test]
fn mkl_eigh_matches_the_hand_written() {
    for (n, seed) in [(576, 11), (144, 12)] {
        let g = gram(n, seed);
        let (mut wn, mut vn) = (vec![0f64; n], vec![C64::default(); n * n]);
        let (mut wm, mut vm) = (wn.clone(), vn.clone());
        Eigh::new(n).run(&g, &mut wn, &mut vn).unwrap();
        eigh(&g, n, &mut wm, &mut vm).unwrap();
        let top = wn.iter().fold(0f64, |m, v| m.max(v.abs()));
        let lam = wn
            .iter()
            .zip(&wm)
            .fold(0f64, |m, (a, b)| m.max((a - b).abs()))
            / top;
        let dot: C64 = (0..n)
            .map(|i| vn[i * n + n - 1].conj() * vm[i * n + n - 1])
            .sum();
        let topvec = 1.0 - crate::kernels::math::exact::cabs(dot);
        let (pn, pm) = (projector(&vn, n), projector(&vm, n));
        let proj = pn.iter().zip(&pm).fold(0f64, |m, (a, b)| {
            m.max(crate::kernels::math::exact::cabs(a - b))
        });
        eprintln!("eigh {n}: lambda rel {lam:.3e}, 1-|<v,v>| {topvec:.3e}, projector {proj:.3e}");
        assert!(lam <= LAMBDA_RTOL, "{n}: {lam:e}");
        assert!(topvec.abs() <= TOPVEC_TOL, "{n}: {topvec:e}");
        assert!(proj <= PROJ_TOL, "{n}: {proj:e}");
    }
}

#[test]
fn mkl_eigh_refuses_what_the_hand_written_refuses() {
    let n = 5;
    let mut g = gram(n, 3);
    let (mut w, mut v) = (vec![0f64; n], vec![C64::default(); n * n]);
    assert!(eigh(&g, n, &mut w[..4], &mut v).is_err());
    g[2 * n + 1] = C64::new(f64::NAN, 0.0);
    let e = eigh(&g, n, &mut w, &mut v).unwrap_err();
    assert!(e.to_string().contains("non-finite"), "{e}");
    assert!(eigh(&[], 0, &mut [], &mut []).is_ok());
}
