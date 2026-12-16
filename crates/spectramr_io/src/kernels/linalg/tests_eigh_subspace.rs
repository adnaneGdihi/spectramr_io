//! `Eigh::top_subspace` against `Eigh::run`: the same number kept and the same projector
//! `P = sum v v^H`, which is what ESPIRiT's calibration reads.

use super::eigh::{C64, Eigh};
use super::tests_eigh::hermitian;

/// `max |P_sub - P_run|`; measured near 1e-14 on these cases.
const P_TOL: f64 = 1e-10;

fn projector(rows: &[C64], keep: usize, n: usize) -> Vec<C64> {
    let mut p = vec![C64::default(); n * n];
    for r in 0..keep {
        let v = &rows[r * n..r * n + n];
        for i in 0..n {
            for j in 0..n {
                p[i * n + j] += v[i] * v[j].conj();
            }
        }
    }
    p
}

fn check(a: &[C64], n: usize, rel: f64, max_keep: usize, what: &str) {
    let (mut w, mut v) = (vec![0f64; n], vec![C64::default(); n * n]);
    Eigh::new(n).run(a, &mut w, &mut v).unwrap();
    let top = w[n - 1];
    // An eigenvalue within roundoff of the cut (a zero one at rel = 0) may fall either side.
    let cut = super::keep_threshold(rel, top, n);
    let tol = 64.0 * n as f64 * f64::EPSILON * top.abs().max(1.0);
    let count = |x: f64| w.iter().filter(|&&l| l > x).count().min(max_keep).max(1);
    let (fewest, most) = (count(cut + tol), count(cut - tol));
    let mut rows = Vec::new();
    let mut e = Eigh::new(n);
    let (lam, keep) = e.top_subspace(a, rel, max_keep, &mut rows).unwrap();
    assert!(
        (fewest..=most).contains(&keep),
        "{what}: keep {keep} not in {fewest}..={most}"
    );
    assert!((lam - top).abs() <= 1e-13 * top.abs().max(1.0), "{what}");
    let mut again = Vec::new();
    assert_eq!(
        e.top_subspace(a, rel, max_keep, &mut again).unwrap().1,
        keep
    );
    assert_eq!(rows, again, "{what}: not repeatable");
    // Orthonormal rows.
    for r in 0..keep {
        for s in 0..keep {
            let d: C64 = (0..n)
                .map(|i| rows[r * n + i].conj() * rows[s * n + i])
                .sum();
            let want = if r == s { 1.0 } else { 0.0 };
            assert!((d - want).norm() < 1e-11, "{what}: <{r},{s}> = {d}");
        }
    }
    // The projector is basis-invariant only when the cut does not split a cluster.
    let cut = keep < n && (w[n - keep] - w[n - keep - 1]) < 1e-6 * top.abs().max(1.0);
    if !cut {
        let mut cols = Vec::with_capacity(keep * n);
        for c in (n - keep..n).rev() {
            cols.extend((0..n).map(|i| v[i * n + c]));
        }
        let (p, q) = (projector(&rows, keep, n), projector(&cols, keep, n));
        let d = p
            .iter()
            .zip(&q)
            .fold(0f64, |m, (x, y)| m.max((x - y).norm()));
        assert!(d < P_TOL, "{what}: max|dP| {d:.3e}");
    }
}

#[test]
fn subspace_matches_the_full_decomposition() {
    for n in [1, 2, 5, 16, 36, 64, 144] {
        for (rank, shift) in [(n, 0.0), ((n / 3).max(1), 0.0), ((n / 2).max(1), 1e-4)] {
            let a = hermitian(n, rank, shift, n as u64 * 7 + rank as u64);
            for (rel, max_keep) in [(0.0004, usize::MAX), (0.02, usize::MAX), (0.0, 3)] {
                check(
                    &a,
                    n,
                    rel,
                    max_keep,
                    &format!("n={n} rank={rank} rel={rel}"),
                );
            }
        }
    }
}

#[test]
fn subspace_keeps_a_repeated_eigenvalue_apart() {
    // Two identical blocks: every eigenvalue is double, including the largest.
    let (h, n) = (8, 16);
    let b = hermitian(h, h, 0.0, 11);
    let mut a = vec![C64::default(); n * n];
    for i in 0..h {
        for j in 0..h {
            a[i * n + j] = b[i * h + j];
            a[(i + h) * n + j + h] = b[i * h + j];
        }
    }
    check(&a, n, 0.01, usize::MAX, "double");
    let mut eye = vec![C64::default(); n * n];
    (0..n).for_each(|i| eye[i * n + i] = C64::new(1.0, 0.0));
    check(&eye, n, 0.5, usize::MAX, "identity");
}

#[test]
fn subspace_refuses_non_finite_input() {
    let mut rows = Vec::new();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut a = hermitian(6, 6, 0.0, 5);
        a[13] = C64::new(bad, 0.0);
        assert!(
            Eigh::new(6).top_subspace(&a, 0.01, 4, &mut rows).is_err(),
            "{bad}"
        );
    }
}
