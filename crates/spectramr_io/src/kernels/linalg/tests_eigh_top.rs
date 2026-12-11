//! `Eigh::top` against `Eigh::run`: the largest eigenvalue and its vector up to phase.

use super::eigh::{C64, Eigh};
use super::tests_eigh::hermitian;

/// `|lam_top - lam_run| / max(1, |lam_run|)`; measured below 1e-15 on these cases.
const LAM_TOL: f64 = 1e-13;
/// `1 - |<v_top, v_run>|` for a simple largest eigenvalue; measured below 1e-15.
const VEC_TOL: f64 = 1e-12;

fn check(a: &[C64], n: usize, what: &str) {
    let (mut w, mut v) = (vec![0f64; n], vec![C64::default(); n * n]);
    Eigh::new(n).run(a, &mut w, &mut v).unwrap();
    let mut top = vec![C64::default(); n];
    let mut e = Eigh::new(n);
    let lam = e.top(a, &mut top).unwrap();
    // A second call on the same workspace gives bitwise the same answer.
    let mut again = vec![C64::default(); n];
    assert_eq!(
        e.top(a, &mut again).unwrap().to_bits(),
        lam.to_bits(),
        "{what}"
    );
    assert_eq!(top, again, "{what}");
    let want = w[n - 1];
    assert!(
        (lam - want).abs() <= LAM_TOL * want.abs().max(1.0),
        "{what}: {lam} vs {want}"
    );
    let gap = if n > 1 { want - w[n - 2] } else { 1.0 };
    if gap > 1e-6 * want.abs().max(1.0) {
        let dot: C64 = (0..n).map(|i| v[i * n + n - 1].conj() * top[i]).sum();
        assert!(
            1.0 - dot.norm() <= VEC_TOL,
            "{what}: 1-|dot| {:.3e}",
            1.0 - dot.norm()
        );
    }
    let unit: f64 = top.iter().map(|z| z.norm_sqr()).sum();
    assert!((unit - 1.0).abs() < 1e-13, "{what}: |v|^2 {unit}");
}

#[test]
fn top_matches_the_full_decomposition() {
    for n in [1, 2, 3, 4, 5, 8, 13, 16, 24, 33] {
        for (rank, shift) in [(n, 0.0), (1, 0.0), ((n / 2).max(1), 0.1), (2 * n, -0.5)] {
            check(
                &hermitian(n, rank, shift, n as u64 * 31 + rank as u64),
                n,
                &format!("n={n} rank={rank}"),
            );
        }
    }
}

#[test]
fn top_handles_diagonal_and_block_diagonal_matrices() {
    let n = 6;
    let mut a = vec![C64::default(); n * n];
    for (i, d) in [0.3, 2.0, -1.0, 0.7, 1.5, 0.0].iter().enumerate() {
        a[i * n + i] = C64::new(*d, 0.0);
    }
    check(&a, n, "diagonal");
    a[n + 2] = C64::new(0.1, 0.2);
    a[2 * n + 1] = C64::new(0.1, -0.2);
    check(&a, n, "block");
    let mut zero = vec![C64::default(); 16];
    zero[0] = C64::new(0.0, 0.0);
    let mut t = vec![C64::default(); 4];
    assert_eq!(Eigh::new(4).top(&zero, &mut t).unwrap(), 0.0);
}

#[test]
fn top_refuses_non_finite_and_wrong_sizes() {
    let mut v = vec![C64::default(); 4];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for at in [0, 4, 5, 15] {
            // Lower triangle and diagonal only: the upper triangle is never read.
            let mut a = hermitian(4, 4, 0.0, 3);
            a[at] = C64::new(bad, 0.0);
            assert!(Eigh::new(4).top(&a, &mut v).is_err(), "{bad} at {at}");
        }
    }
    let a = hermitian(4, 4, 0.0, 3);
    assert!(Eigh::new(4).top(&a[..15], &mut v).is_err());
    assert!(Eigh::new(0).top(&[], &mut []).is_err());
}
