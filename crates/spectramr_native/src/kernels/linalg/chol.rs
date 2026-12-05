//! The lower Cholesky factor `L` (`L L^T = A`) of a small symmetric positive-definite float64
//! matrix, row-major `n x n`, in the Cholesky-Banachiewicz order (LAPACK `potrf` runs the same
//! unblocked recurrence on a small matrix; a sum may round differently in the last bit). A
//! non-positive pivot raises.

use super::super::super::core::error::{Error, Result};

pub fn cholesky(a: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n {
        return Err(Error::Value(format!(
            "cholesky: {} values for {n} x {n}",
            a.len()
        )));
    }
    let mut l = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum();
            if i == j {
                let d = a[i * n + i] - s;
                if d.is_nan() || d <= 0.0 {
                    return Err(Error::Value(format!(
                        "the matrix is not positive definite (pivot {i} is {d})"
                    )));
                }
                l[i * n + i] = d.sqrt();
            } else {
                l[i * n + j] = (a[i * n + j] - s) / l[j * n + j];
            }
        }
    }
    Ok(l)
}
