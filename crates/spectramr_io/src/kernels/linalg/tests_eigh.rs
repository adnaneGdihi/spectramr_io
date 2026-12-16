use super::super::super::rng::Stream;
use super::eigh::{C64, Eigh, fix_phase};

/// A random `n x n` Hermitian matrix `B B^H / n` of rank `rank` (plus `shift I`).
pub fn hermitian(n: usize, rank: usize, shift: f64, seed: u64) -> Vec<C64> {
    let mut z = vec![0f64; 2 * n * rank];
    Stream::from_seed(seed).fill_normal_f64(0, &mut z).unwrap();
    let b = |i: usize, k: usize| C64::new(z[2 * (i * rank + k)], z[2 * (i * rank + k) + 1]);
    let mut a = vec![C64::default(); n * n];
    for i in 0..n {
        for j in 0..n {
            let s: C64 = (0..rank).map(|k| b(i, k) * b(j, k).conj()).sum();
            a[i * n + j] = s / n as f64;
        }
        a[i * n + i] += shift;
    }
    a
}

/// `max |A V - V diag(w)|` and `max |V^H V - I|`.
pub fn residuals(a: &[C64], w: &[f64], v: &[C64], n: usize) -> (f64, f64) {
    let (mut r, mut o) = (0f64, 0f64);
    for i in 0..n {
        for j in 0..n {
            let av: C64 = (0..n).map(|k| a[i * n + k] * v[k * n + j]).sum();
            r = r.max(crate::kernels::math::exact::cabs(av - v[i * n + j] * w[j]));
            let g: C64 = (0..n).map(|k| v[k * n + i].conj() * v[k * n + j]).sum();
            o = o.max(crate::kernels::math::exact::cabs(
                g - if i == j { 1.0 } else { 0.0 },
            ));
        }
    }
    (r, o)
}

fn solve(a: &[C64], n: usize) -> (Vec<f64>, Vec<C64>) {
    let (mut w, mut v) = (vec![0.0; n], vec![C64::default(); n * n]);
    Eigh::new(n).run(a, &mut w, &mut v).unwrap();
    (w, v)
}

#[test]
fn decomposes_random_hermitian_matrices_of_every_size() {
    for n in [1, 2, 3, 4, 5, 8, 16, 17, 32, 64, 144] {
        let a = hermitian(n, n, 0.0, n as u64);
        let (w, v) = solve(&a, n);
        let scale = w.iter().fold(0f64, |m, x| m.max(x.abs())).max(1.0);
        let (r, o) = residuals(&a, &w, &v, n);
        assert!(r < 1e-12 * scale * n as f64, "n {n}: residual {r}");
        assert!(o < 1e-12 * n as f64, "n {n}: orthogonality {o}");
        assert!(w.windows(2).all(|p| p[0] <= p[1]), "n {n}: not ascending");
        for (j, z) in v[..n].iter().enumerate() {
            assert_eq!(z.im, 0.0, "n {n}: component 0 of vector {j} is not real");
        }
    }
}

#[test]
fn rank_deficient_and_degenerate_spectra() {
    for (n, rank) in [(8, 3), (16, 1), (6, 0)] {
        let a = hermitian(n, rank, 0.0, 7);
        let (w, v) = solve(&a, n);
        let (r, o) = residuals(&a, &w, &v, n);
        assert!(r < 1e-12 && o < 1e-12, "n {n} rank {rank}: {r} {o}");
        assert!(w[..n - rank].iter().all(|x| x.abs() < 1e-12));
    }
    let mut eye = vec![C64::default(); 25];
    for i in 0..5 {
        eye[i * 5 + i] = C64::new(2.0, 0.0);
    }
    let (w, v) = solve(&eye, 5);
    assert!(w.iter().all(|&x| x == 2.0));
    let (_, o) = residuals(&eye, &w, &v, 5);
    assert!(o < 1e-15);
}

#[test]
fn reads_only_the_lower_triangle() {
    let n = 6;
    let a = hermitian(n, n, 1.0, 3);
    let mut b = a.clone();
    for i in 0..n {
        for j in i + 1..n {
            b[i * n + j] = C64::new(99.0, -5.0);
        }
        b[i * n + i].im = 3.0;
    }
    let (wa, va) = solve(&a, n);
    let (wb, vb) = solve(&b, n);
    assert_eq!(wa, wb);
    assert_eq!(va, vb);
}

#[test]
fn non_finite_input_raises_without_panicking() {
    for bad in [f64::NAN, f64::INFINITY] {
        let mut a = hermitian(4, 4, 0.0, 1);
        a[2 * 4 + 1] = C64::new(bad, 0.0);
        let (mut w, mut v) = (vec![0.0; 4], vec![C64::default(); 16]);
        assert!(Eigh::new(4).run(&a, &mut w, &mut v).is_err());
    }
    let (mut w, mut v) = (vec![0.0; 3], vec![C64::default(); 9]);
    assert!(
        Eigh::new(3)
            .run(&[C64::default(); 4], &mut w, &mut v)
            .is_err()
    );
}

#[test]
fn workspace_reuse_gives_the_same_bits() {
    let n = 12;
    let mut e = Eigh::new(n);
    let (a, b) = (hermitian(n, n, 0.0, 1), hermitian(n, n, 0.0, 2));
    let (mut w1, mut v1) = (vec![0.0; n], vec![C64::default(); n * n]);
    let (mut w2, mut v2) = (vec![0.0; n], vec![C64::default(); n * n]);
    e.run(&a, &mut w1, &mut v1).unwrap();
    e.run(&b, &mut w2, &mut v2).unwrap();
    e.run(&a, &mut w2, &mut v2).unwrap();
    assert_eq!((w1, v1), (w2, v2));
}

#[test]
fn fix_phase_makes_the_first_significant_component_real_positive() {
    let n = 5;
    let (_, mut v) = solve(&hermitian(n, n, 0.0, 9), n);
    for j in 0..n {
        for row in v.chunks_exact_mut(n) {
            row[j] *= C64::new(0.6, -0.8);
        }
        v[j] = C64::default();
        fix_phase(&mut v, n, j, 1e-12);
        let first = v[n + j];
        assert!(first.im.abs() < 1e-15 && first.re > 0.0);
    }
}

#[test]
fn a_column_of_residue_far_below_the_matrix_stays_finite() {
    // 1e-160 below the diagonal: r (r + |alpha|) is subnormal and an unscaled reflector is inf,
    // the shape an exactly replicated coil Gram reaches (noisefit `an_unconstrained_...`)
    let mut a = vec![C64::default(); 9];
    for (i, x) in [
        (0, 1.0),
        (1, 1e-160),
        (3, 1e-160),
        (4, 2.0),
        (5, 0.5),
        (7, 0.5),
        (8, 3.0),
    ] {
        a[i] = C64::new(x, 0.0);
    }
    let (w, v) = solve(&a, 3);
    let (r, o) = residuals(&a, &w, &v, 3);
    assert!(r < 1e-14 && o < 1e-14, "{w:?} {r} {o}");
    let mut top = vec![C64::default(); 3];
    let l = Eigh::new(3).top(&a, &mut top).unwrap();
    assert!((l - (2.5 + 0.5f64.sqrt())).abs() < 1e-14, "{l}");
    assert!(top.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
}
