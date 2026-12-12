//! The largest eigenpair alone, for callers that read nothing else (ESPIRiT's per-pixel maps),
//! and the leading invariant subspace (ESPIRiT's calibration projector):
//! the same Householder reduction as [`Eigh::run`], then the tridiagonal's largest eigenvalue by
//! Sturm bisection to rounding, its eigenvector by inverse iteration (LU with partial pivoting,
//! a fixed three solves from a fixed start), and the reflectors applied to that one vector.
//! It skips the `O(n^3)` accumulation and rotation of every eigenvector, which is most of
//! `run`'s cost. Agreement with `run`: eigenvalue to a few ulps, vector to rounding up to its
//! phase, when the largest eigenvalue is simple (`linalg/tests_eigh.rs`). Sequential.

use super::super::super::super::core::error::{Error, Result};
use super::{C64, Eigh};

impl Eigh {
    /// The Householder reduction of `a` with its reflectors kept; returns the tridiagonal's
    /// diagonal, leaves its real off-diagonal `|s_k|` in `e` and the phases `D` (as in `run`)
    /// in `u`.
    fn reduce(&mut self, a: &[C64]) -> Result<Vec<f64>> {
        let n = self.n;
        self.load(a)?;
        if self.hb.len() != n {
            self.hv = vec![C64::default(); n * n];
            self.hb = vec![0.0; n];
        }
        self.tridiagonalise(None);
        let mut ph = C64::new(1.0, 0.0);
        let mut d = vec![0.0; n];
        for k in 0..n {
            d[k] = self.b[k * n + k].re;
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
        Ok(d)
    }

    /// `v = Q D z`: the eigenvector of `a` from the tridiagonal's eigenvector `z`.
    fn back(&self, z: &[f64], v: &mut [C64]) {
        let n = self.n;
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
    }

    fn sizes(&self, a: &[C64], v: usize, what: &str) -> Result<()> {
        let n = self.n;
        if n == 0 || a.len() != n * n || v != n {
            return Err(Error::Value(format!(
                "eigh {what} of {n}x{n}: a {}, v {v} elements",
                a.len()
            )));
        }
        Ok(())
    }

    /// The largest eigenvalue of the `n x n` row-major Hermitian `a` (lower triangle read) and a
    /// unit eigenvector of it into `v` (`n` values). Non-finite input raises.
    pub fn top(&mut self, a: &[C64], v: &mut [C64]) -> Result<f64> {
        self.sizes(a, v.len(), "top")?;
        let d = self.reduce(a)?;
        let n = self.n;
        let lam = kth(&d, &self.e[..n], n - 1);
        let z = inverse_iteration(&d, &self.e[..n], lam, 0, &[]);
        self.back(&z, v);
        Ok(lam)
    }

    /// The eigenvectors of every eigenvalue above [`keep_threshold`] (`rel` times the largest, with a
    /// rounding floor; at most `max_keep`,
    /// at least one), as rows of `vecs` (`keep x n`, largest first, orthonormal). Returns the
    /// largest eigenvalue and `keep`. The rows span the same subspace as `run`'s columns; within
    /// a cluster of equal eigenvalues the basis differs, which a projector `sum v v^H` never sees.
    pub fn top_subspace(
        &mut self,
        a: &[C64],
        rel: f64,
        max_keep: usize,
        vecs: &mut Vec<C64>,
    ) -> Result<(f64, usize)> {
        self.sizes(a, self.n, "subspace")?;
        let d = self.reduce(a)?;
        let (n, e) = (self.n, &self.e[..self.n].to_vec());
        let top = kth(&d, e, n - 1);
        let above = n - below(&d, e, keep_threshold(rel, top, n));
        let keep = above.min(max_keep).max(1);
        let mut zs: Vec<Vec<f64>> = Vec::with_capacity(keep);
        for j in 0..keep {
            let lam = if j == 0 { top } else { kth(&d, e, n - 1 - j) };
            let z = inverse_iteration(&d, e, lam, j, &zs);
            zs.push(z);
        }
        vecs.clear();
        vecs.resize(keep * n, C64::default());
        for (z, v) in zs.iter().zip(vecs.chunks_exact_mut(n)) {
            self.back(z, v);
        }
        Ok((top, keep))
    }
}

/// The cut of [`Eigh::top_subspace`]: eigenvalues above it are kept. It is `rel * top`, but never
/// below `16 n eps |top|`, the size of the reduction's rounding error: an eigenvalue that is zero
/// in exact arithmetic comes out as `+-eps |top|` with a sign that depends on the algorithm and the
/// ISA, so `rel = 0` on a rank-deficient matrix would otherwise keep it on some nodes only.
pub fn keep_threshold(rel: f64, top: f64, n: usize) -> f64 {
    (rel * top).max(16.0 * n as f64 * f64::EPSILON * top.abs())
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

/// The `k`-th smallest eigenvalue of `(d, e)`, bisected inside the Gershgorin interval until the
/// bracket no longer shrinks.
fn kth(d: &[f64], e: &[f64], k: usize) -> f64 {
    let n = d.len();
    let r = |i: usize| e[i].abs() + if i > 0 { e[i - 1].abs() } else { 0.0 };
    let mut lo = (0..n).fold(f64::INFINITY, |m, i| m.min(d[i] - r(i)));
    let mut hi = (0..n).fold(f64::NEG_INFINITY, |m, i| m.max(d[i] + r(i)));
    for _ in 0..128 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if below(d, e, mid) > k {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// A unit eigenvector of `(d, e)` for the eigenvalue `lam`: three solves of `(T - lam) z = b`
/// from the fixed start number `seed`, each followed by Gram-Schmidt against `prev`
/// (orthonormal), which keeps the vectors of a cluster of close eigenvalues apart.
fn inverse_iteration(d: &[f64], e: &[f64], lam: f64, seed: usize, prev: &[Vec<f64>]) -> Vec<f64> {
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
                b[i + 1] *= -f;
            }
            swap[i] = true;
        }
    }
    if a[n - 1].abs() < floor {
        a[n - 1] = floor;
    }
    // A fixed start with no special structure, distinct per `seed` (seed 0 is the top vector's).
    let mut z: Vec<f64> = (0..n)
        .map(|i| {
            let k = i + 3 * seed;
            1.0 + 0.5 * ((k * 7 % 11) as f64 / 11.0) - 0.3 * ((i * seed) % 2) as f64
        })
        .collect();
    orthogonalise(&mut z, prev);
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
        orthogonalise(&mut z, prev);
        orthogonalise(&mut z, prev);
        let m = z.iter().fold(0f64, |m, x| m.max(x.abs()));
        if m > 0.0 {
            z.iter_mut().for_each(|x| *x /= m);
        }
    }
    let s = z.iter().map(|x| x * x).sum::<f64>().sqrt();
    if s > 0.0 {
        z.iter_mut().for_each(|x| *x /= s);
    }
    z
}

/// Classical Gram-Schmidt of `z` against the orthonormal `prev`: every projection from the same
/// `z`, then each element subtracts them in row order. The caller runs it twice after a solve
/// (CGS2, as orthogonal as modified Gram-Schmidt); unlike MGS the projections are independent,
/// which is what lets the device compute them in parallel with this exact arithmetic.
fn orthogonalise(z: &mut [f64], prev: &[Vec<f64>]) {
    #[cfg(test)]
    if MGS.with(std::cell::Cell::get) {
        return mgs(z, prev);
    }
    let p: Vec<f64> = prev
        .iter()
        .map(|q| q.iter().zip(z.iter()).map(|(a, b)| a * b).sum())
        .collect();
    for (i, x) in z.iter_mut().enumerate() {
        for (q, pr) in prev.iter().zip(&p) {
            *x -= pr * q[i];
        }
    }
}

/// Test-only: route [`orthogonalise`] through the modified Gram-Schmidt it replaced, to measure
/// the two side by side (`linalg/tests_eigh_ortho.rs`).
#[cfg(test)]
thread_local! {
    pub(in super::super) static MGS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn mgs(z: &mut [f64], prev: &[Vec<f64>]) {
    for q in prev {
        let p: f64 = q.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
        z.iter_mut().zip(q).for_each(|(x, y)| *x -= p * y);
    }
}
