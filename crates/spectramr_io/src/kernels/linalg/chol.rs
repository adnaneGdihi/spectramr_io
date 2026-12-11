//! The lower Cholesky factor `L` (`L L^T = A`) of a small symmetric positive-definite float64
//! matrix, row-major `n x n`, in the Cholesky-Banachiewicz order (LAPACK `potrf` runs the same
//! unblocked recurrence on a small matrix; a sum may round differently in the last bit). A
//! non-positive pivot raises. The band form ([`cholesky_band`], [`solve_band`]) is the same
//! recurrence on a band matrix (the Darcy operator, `datasets/darcy.rs`), bitwise the dense factor.

use super::super::super::core::error::{Error, Result};
use super::eigh::C64;

pub fn cholesky(a: &[f64], n: usize) -> Result<Vec<f64>> {
    let a: Vec<C64> = a.iter().map(|&v| C64::new(v, 0.0)).collect();
    Ok(cholesky_herm(&a, n)?.iter().map(|z| z.re).collect())
}

/// `L L^H = A` of a Hermitian positive-definite complex128 matrix (`torch.linalg.cholesky`); the
/// one recurrence, [`cholesky`] is it on a real matrix (with zero imaginary parts every product
/// and sum rounds as the real recurrence's). The upper triangle of `A` is not read.
pub fn cholesky_herm(a: &[C64], n: usize) -> Result<Vec<C64>> {
    if a.len() != n * n {
        return Err(Error::Value(format!(
            "cholesky: {} values for {n} x {n}",
            a.len()
        )));
    }
    let mut l = vec![C64::new(0.0, 0.0); n * n];
    for i in 0..n {
        for j in 0..=i {
            let s: C64 = (0..j).map(|k| l[i * n + k] * l[j * n + k].conj()).sum();
            if i == j {
                let d = a[i * n + i].re - s.re;
                if d.is_nan() || d <= 0.0 {
                    return Err(Error::Value(format!(
                        "the matrix is not positive definite (pivot {i} is {d})"
                    )));
                }
                l[i * n + i] = C64::new(d.sqrt(), 0.0);
            } else {
                l[i * n + j] = (a[i * n + j] - s) / l[j * n + j].re;
            }
        }
    }
    Ok(l)
}

/// [`cholesky`] of a symmetric positive-definite band matrix with `p` sub-diagonals, stored by
/// rows: `band[i * (p + 1) + t]` is `A[i][i - p + t]` (`t = p` the diagonal; slots left of column
/// 0 are not read). The same recurrence restricted to the band, which `L` shares: `n p^2 / 2`
/// multiply-adds where the dense factor takes `n^3 / 6`. `L` comes back in the same layout.
pub fn cholesky_band(band: &[f64], n: usize, p: usize) -> Result<Vec<f64>> {
    let w = p + 1;
    if band.len() != n * w {
        return Err(Error::Value(format!(
            "cholesky_band: {} values for {n} rows of {w}",
            band.len()
        )));
    }
    let at = |i: usize, j: usize| i * w + j + p - i;
    let mut l = vec![0.0; n * w];
    for i in 0..n {
        let lo = i.saturating_sub(p);
        for j in lo..=i {
            let s: f64 = (lo..j).map(|k| l[at(i, k)] * l[at(j, k)]).sum();
            let a = band[at(i, j)];
            if i == j {
                let d = a - s;
                if d.is_nan() || d <= 0.0 {
                    return Err(Error::Value(format!(
                        "the matrix is not positive definite (pivot {i} is {d})"
                    )));
                }
                l[at(i, i)] = d.sqrt();
            } else {
                l[at(i, j)] = (a - s) / l[at(j, j)];
            }
        }
    }
    Ok(l)
}

/// Solves `L L^T x = b` in place for the band factor of [`cholesky_band`].
pub fn solve_band(l: &[f64], n: usize, p: usize, b: &mut [f64]) {
    let w = p + 1;
    let at = |i: usize, j: usize| i * w + j + p - i;
    for i in 0..n {
        let s: f64 = (i.saturating_sub(p)..i).map(|k| l[at(i, k)] * b[k]).sum();
        b[i] = (b[i] - s) / l[at(i, i)];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n.min(i + w)).map(|k| l[at(k, i)] * b[k]).sum();
        b[i] = (b[i] - s) / l[at(i, i)];
    }
}

#[cfg(test)]
mod tests {
    use super::{cholesky, cholesky_band, solve_band};

    /// A 2-D five-point Laplacian with varying positive weights: SPD, `p = m` sub-diagonals.
    fn laplacian(m: usize) -> (Vec<f64>, usize) {
        let n = m * m;
        let mut a = vec![0.0; n * n];
        for r in 0..n {
            let c = |r: usize| 1.0 + (r as f64 * 0.37).sin().abs();
            for q in [r.wrapping_sub(1), r + 1, r.wrapping_sub(m), r + m] {
                let same_row = q / m == r / m || q.abs_diff(r) == m;
                if q < n && same_row {
                    let v = 0.5 * (c(r) + c(q));
                    a[r * n + q] = -v;
                    a[r * n + r] += v;
                }
            }
            a[r * n + r] += 0.1;
        }
        (a, n)
    }

    #[test]
    fn band_factor_is_the_dense_factor_bitwise_and_solves() {
        let m = 7;
        let (a, n) = laplacian(m);
        let dense = cholesky(&a, n).unwrap();
        let w = m + 1;
        let mut band = vec![0.0; n * w];
        for i in 0..n {
            for j in i.saturating_sub(m)..=i {
                band[i * w + j + m - i] = a[i * n + j];
            }
        }
        let l = cholesky_band(&band, n, m).unwrap();
        for i in 0..n {
            for j in i.saturating_sub(m)..=i {
                assert_eq!(l[i * w + j + m - i].to_bits(), dense[i * n + j].to_bits());
            }
        }
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.11).cos()).collect();
        let mut b: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum())
            .collect();
        solve_band(&l, n, m, &mut b);
        let err = b
            .iter()
            .zip(&x)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0, f64::max);
        assert!(err < 1e-12, "{err}");
        band[0] = f64::NAN;
        band[m] = -1.0;
        assert!(cholesky_band(&band, n, m).is_err());
    }
}
