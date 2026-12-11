//! The largest eigenpair alone, for callers that read nothing else (ESPIRiT's per-pixel maps):
//! the same Householder reduction as [`Eigh::run`], then the tridiagonal's largest eigenvalue by
//! Sturm bisection to rounding, its eigenvector by inverse iteration (LU with partial pivoting,
//! a fixed three solves from a fixed start), and the reflectors applied to that one vector.
//! It skips the `O(n^3)` accumulation and rotation of every eigenvector, which is most of
//! `run`'s cost. Agreement with `run`: eigenvalue to a few ulps, vector to rounding up to its
//! phase, when the largest eigenvalue is simple (`linalg/tests_eigh.rs`). Sequential.

use super::super::super::super::core::error::{Error, Result};
use super::{C64, Eigh};

impl Eigh {
    /// The largest eigenvalue of the `n x n` row-major Hermitian `a` (lower triangle read) and a
    /// unit eigenvector of it into `v` (`n` values). Non-finite input raises.
    pub fn top(&mut self, a: &[C64], v: &mut [C64]) -> Result<f64> {
        let n = self.n;
        if n == 0 || a.len() != n * n || v.len() != n {
            return Err(Error::Value(format!(
                "eigh top of {n}x{n}: a {}, v {} elements",
                a.len(),
                v.len()
            )));
        }
        self.load(a)?;
        if self.hb.len() != n {
            self.hv = vec![C64::default(); n * n];
            self.hb = vec![0.0; n];
        }
        self.tridiagonalise(None);
        // d in `p.re`, the phases D (as in `run`) in `u`, the real off-diagonal |s_k| in `e`.
        let mut ph = C64::new(1.0, 0.0);
        for k in 0..n {
            self.p[k] = C64::new(self.b[k * n + k].re, 0.0);
            self.u[k] = ph;
            self.e[k] = 0.0;
            if k + 1 < n {
                let s = self.b[(k + 1) * n + k];
                let r = crate::kernels::math::exact::cabs(s);
                self.e[k] = r;
                if r > 0.0 {
                    ph *= s / r;
                }
            }
        }
        let d: Vec<f64> = self.p.iter().map(|z| z.re).collect();
        let lam = largest(&d, &self.e[..n]);
        let z = inverse_iteration(&d, &self.e[..n], lam);
        for k in 0..n {
            v[k] = self.u[k] * z[k];
        }
        for k in (0..n.saturating_sub(2)).rev() {
            let beta = self.hb[k];
            if beta == 0.0 {
                continue;
            }
            let u = &self.hv[k * n..k * n + n - k - 1];
            let t = beta
                * u.iter()
                    .zip(&v[k + 1..])
                    .map(|(x, y)| x.conj() * y)
                    .sum::<C64>();
            for (y, x) in v[k + 1..].iter_mut().zip(u) {
                *y -= t * x;
            }
        }
        Ok(lam)
    }
}

/// Eigenvalues of the tridiagonal `(d, e)` below `x` (Sturm count).
fn below(d: &[f64], e: &[f64], x: f64) -> usize {
    let tiny = f64::MIN_POSITIVE;
    let mut q = d[0] - x;
    let mut c = usize::from(q < 0.0);
    for i in 1..d.len() {
        if q.abs() < tiny {
            q = -tiny;
        }
        q = d[i] - x - e[i - 1] * e[i - 1] / q;
        c += usize::from(q < 0.0);
    }
    c
}

/// The largest eigenvalue of `(d, e)`, bisected inside the Gershgorin interval until the bracket
/// no longer shrinks.
fn largest(d: &[f64], e: &[f64]) -> f64 {
    let n = d.len();
    let r = |i: usize| e[i].abs() + if i > 0 { e[i - 1].abs() } else { 0.0 };
    let mut lo = (0..n).fold(f64::INFINITY, |m, i| m.min(d[i] - r(i)));
    let mut hi = (0..n).fold(f64::NEG_INFINITY, |m, i| m.max(d[i] + r(i)));
    for _ in 0..128 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if below(d, e, mid) == n {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// A unit eigenvector of `(d, e)` for the eigenvalue `lam`: three solves of `(T - lam) z = b`.
fn inverse_iteration(d: &[f64], e: &[f64], lam: f64) -> Vec<f64> {
    let n = d.len();
    let norm = (0..n).fold(0f64, |m, i| m.max(d[i].abs() + e[i].abs()));
    // The zero matrix: every vector is an eigenvector, and a unit pivot keeps the solve finite.
    let floor = if norm > 0.0 { f64::EPSILON * norm } else { 1.0 };
    // dgttrf: a diagonal, c multipliers, b and b2 the two superdiagonals, swap per row.
    let mut a: Vec<f64> = d.iter().map(|x| x - lam).collect();
    let mut c: Vec<f64> = e[..n - 1].to_vec();
    let mut b: Vec<f64> = e[..n - 1].to_vec();
    let mut b2 = vec![0.0; n];
    let mut swap = vec![false; n];
    for i in 0..n - 1 {
        if a[i].abs() >= c[i].abs() {
            if a[i] == 0.0 {
                a[i] = floor;
            }
            let f = c[i] / a[i];
            c[i] = f;
            a[i + 1] -= f * b[i];
        } else {
            let f = a[i] / c[i];
            a[i] = c[i];
            c[i] = f;
            let t = b[i];
            b[i] = a[i + 1];
            a[i + 1] = t - f * a[i + 1];
            if i + 2 < n {
                b2[i] = b[i + 1];
                b[i + 1] = -f * b[i + 1];
            }
            swap[i] = true;
        }
    }
    if a[n - 1].abs() < floor {
        a[n - 1] = floor;
    }
    // A fixed start with no special structure.
    let mut z: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.5 * ((i * 7 % 11) as f64 / 11.0))
        .collect();
    for _ in 0..3 {
        for i in 0..n - 1 {
            if swap[i] {
                z.swap(i, i + 1);
            }
            z[i + 1] -= c[i] * z[i];
        }
        for i in (0..n).rev() {
            let mut s = z[i];
            if i + 1 < n {
                s -= b[i] * z[i + 1];
            }
            if i + 2 < n {
                s -= b2[i] * z[i + 2];
            }
            z[i] = s / a[i];
        }
        let m = z.iter().fold(0f64, |m, x| m.max(x.abs()));
        z.iter_mut().for_each(|x| *x /= m);
    }
    let s = z.iter().map(|x| x * x).sum::<f64>().sqrt();
    z.iter_mut().for_each(|x| *x /= s);
    z
}
