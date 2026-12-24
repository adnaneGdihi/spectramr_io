//! The inverse of a small complex128 matrix (`torch.linalg.inv` on `n x n`, `n` a handful):
//! Gauss-Jordan with partial pivoting on the largest `|re| + |im|` (LAPACK's `izamax`). An exactly
//! zero or NaN pivot raises, as torch raises on a singular input. Row-major; the batch form runs
//! one matrix per task, so the result does not depend on the thread count. Equivalence: the
//! rounding of a LU solve, a few ulps of float64 times the condition number.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::eigh::C64;

fn key(z: C64) -> f64 {
    z.re.abs() + z.im.abs()
}

/// `out = a^-1` for one row-major `n x n` matrix.
pub fn invert(a: &[C64], n: usize, out: &mut [C64]) -> Result<()> {
    if a.len() != n * n || out.len() != n * n {
        return Err(Error::Value(format!(
            "inverse: {} values in and {} out for {n} x {n}",
            a.len(),
            out.len()
        )));
    }
    let mut w = a.to_vec();
    out.fill(C64::new(0.0, 0.0));
    (0..n).for_each(|i| out[i * n + i] = C64::new(1.0, 0.0));
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| key(w[i * n + k]).total_cmp(&key(w[j * n + k])))
            .unwrap_or(k);
        let pivot = w[p * n + k];
        if pivot.re == 0.0 && pivot.im == 0.0 || pivot.re.is_nan() || pivot.im.is_nan() {
            return Err(Error::Value(format!(
                "inverse: the matrix is singular (pivot {k} is {pivot})"
            )));
        }
        if p != k {
            for j in 0..n {
                w.swap(p * n + j, k * n + j);
                out.swap(p * n + j, k * n + j);
            }
        }
        let inv = C64::new(1.0, 0.0) / pivot;
        for j in 0..n {
            w[k * n + j] *= inv;
            out[k * n + j] *= inv;
        }
        for i in (0..n).filter(|&i| i != k) {
            let f = w[i * n + k];
            for j in 0..n {
                let (wk, ok) = (w[k * n + j], out[k * n + j]);
                w[i * n + j] -= f * wk;
                out[i * n + j] -= f * ok;
            }
        }
    }
    Ok(())
}

/// `x` of `a x = b`, `a` `(k, k)` and `b` `(k, m)` row-major, by elimination with row pivoting; a
/// singular `a` leaves non-finite values.
pub fn solve(mut a: Vec<C64>, mut b: Vec<C64>, k: usize) -> Vec<C64> {
    let m = b.len() / k;
    for j in 0..k {
        let pivot = (j..k)
            .max_by(|&x, &y| a[x * k + j].norm().total_cmp(&a[y * k + j].norm()))
            .unwrap_or(j);
        (0..k).for_each(|c| a.swap(j * k + c, pivot * k + c));
        (0..m).for_each(|c| b.swap(j * m + c, pivot * m + c));
        for r in j + 1..k {
            let f = a[r * k + j] / a[j * k + j];
            (j..k).for_each(|c| a[r * k + c] = a[r * k + c] - f * a[j * k + c]);
            (0..m).for_each(|c| b[r * m + c] = b[r * m + c] - f * b[j * m + c]);
        }
    }
    for j in (0..k).rev() {
        for c in 0..m {
            let s: C64 = (j + 1..k).map(|r| a[j * k + r] * b[r * m + c]).sum();
            b[j * m + c] = (b[j * m + c] - s) / a[j * k + j];
        }
    }
    b
}

/// `out[i] = a[i]^-1` for each `n x n` matrix of the batch.
pub fn invert_batch(a: &[C64], n: usize, out: &mut [C64], threads: usize) -> Result<()> {
    if a.len() != out.len() || n == 0 || !a.len().is_multiple_of(n * n) {
        return Err(Error::Value(format!(
            "inverse: {} values in and {} out are not a batch of {n} x {n}",
            a.len(),
            out.len()
        )));
    }
    let threads = scoped_par::threads_for(a.len() * 16, threads);
    scoped_par::try_for_each_run(out, n * n, threads, |first, run| {
        for (k, o) in run.chunks_mut(n * n).enumerate() {
            let at = (first + k) * n * n;
            invert(&a[at..at + n * n], n, o)?;
        }
        Ok(())
    })
}
