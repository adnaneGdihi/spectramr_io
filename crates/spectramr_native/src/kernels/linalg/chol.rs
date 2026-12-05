//! The lower Cholesky factor `L` (`L L^T = A`) of a small symmetric positive-definite float64
//! matrix, row-major `n x n`, in the Cholesky-Banachiewicz order (LAPACK `potrf` runs the same
//! unblocked recurrence on a small matrix; a sum may round differently in the last bit). A
//! non-positive pivot raises.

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
