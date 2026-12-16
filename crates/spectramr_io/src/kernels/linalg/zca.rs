//! `coil_basis.zca_whitener` and `coil_whitening._Basis`: the Hermitian `Sigma^{-1/2}` (whitener)
//! and `Sigma^{1/2}` (unwhitener) of a noise covariance, of its kept block `Sigma_KK` when a coil
//! subset is given (embedded at full size with zero rows and columns for the dropped coils).
//!
//! Same checks, in the owner's order and with its error class (ValueError): a gross asymmetry
//! above `100 eps(input dtype) max|Sigma|`, a non-positive smallest eigenvalue, a condition above
//! `max_condition`. The eigendecomposition is of `(Sigma + Sigma^H) / 2` in float64
//! ([`super::Eigh`]); `V diag(lambda^{-+1/2}) V^H` is independent of the eigenvectors' phases, so
//! the matrices are compared to the owner directly. The owner rounds them to complex64 at the end;
//! the caller does too. The owner computes the reported condition with a second `eigvalsh` of the
//! unsymmetrised block; this reports the symmetrised one (equal to float64 rounding).
//! Non-finite input raises here; the owner's NaN check compares false, so it does not raise there.

use super::super::super::core::error::{Error, Result};
use super::{C64, Eigh};

#[derive(Debug)]
pub struct Zca {
    /// `n x n` row-major `Sigma_KK^{-1/2}`, embedded.
    pub whiten: Vec<C64>,
    /// `n x n` row-major `Sigma_KK^{1/2}`, embedded.
    pub unwhiten: Vec<C64>,
    pub condition: f64,
    pub kept: usize,
}

/// The ZCA pair of the `n x n` row-major `cov` (restricted to `keep` when some coil is dropped).
/// `eps` is the machine epsilon of the covariance's dtype as the owner received it.
pub fn zca(
    cov: &[C64],
    n: usize,
    keep: Option<&[bool]>,
    eps: f64,
    max_condition: f64,
) -> Result<Zca> {
    if n == 0 || cov.len() != n * n {
        return Err(Error::Value(format!(
            "cov must be a square [C, C] matrix, got {} values for C = {n}.",
            cov.len()
        )));
    }
    if keep.is_some_and(|k| k.len() != n) {
        return Err(Error::Value(format!("keep must have {n} entries")));
    }
    let index: Vec<usize> = match keep {
        Some(k) => (0..n).filter(|&i| k[i]).collect(),
        None => (0..n).collect(),
    };
    let m = index.len();
    if m == 0 {
        return Err(Error::Value("keep drops every coil".into()));
    }
    let block: Vec<C64> = index
        .iter()
        .flat_map(|&i| index.iter().map(move |&j| (i, j)))
        .map(|(i, j)| cov[i * n + j])
        .collect();
    let (mut asym, mut big) = (0f64, 0f64);
    for i in 0..m {
        for j in 0..m {
            asym = asym.max(crate::kernels::math::exact::cabs(
                block[i * m + j] - block[j * m + i].conj(),
            ));
            big = big.max(crate::kernels::math::exact::cabs(block[i * m + j]));
        }
    }
    if asym > 100.0 * eps * big {
        return Err(Error::Value(
            "cov is not Hermitian; a noise covariance must equal its conjugate transpose.".into(),
        ));
    }
    let sym: Vec<C64> = (0..m * m)
        .map(|t| (block[t] + block[(t % m) * m + t / m].conj()) * 0.5)
        .collect();
    let (mut w, mut v) = (vec![0f64; m], vec![C64::default(); m * m]);
    Eigh::new(m).run(&sym, &mut w, &mut v)?;
    let (low, high) = (w[0], w[m - 1]);
    if low <= 0.0 {
        return Err(Error::Value(not_positive_definite(low)));
    }
    let condition = high / low;
    if condition > max_condition {
        return Err(Error::Value(ill_conditioned(condition, max_condition)));
    }
    let root: Vec<f64> = w.iter().map(|l| l.sqrt()).collect();
    let mut whiten = vec![C64::default(); n * n];
    let mut unwhiten = vec![C64::default(); n * n];
    for (a, &i) in index.iter().enumerate() {
        for (b, &j) in index.iter().enumerate() {
            let (mut s, mut r) = (C64::default(), C64::default());
            for t in 0..m {
                let outer = v[a * m + t] * v[b * m + t].conj();
                s += outer / root[t];
                r += outer * root[t];
            }
            whiten[i * n + j] = s;
            unwhiten[i * n + j] = r;
        }
    }
    Ok(Zca {
        whiten,
        unwhiten,
        condition,
        kept: m,
    })
}

/// The refusal of a covariance whose smallest eigenvalue `low` is not positive.
pub fn not_positive_definite(low: f64) -> String {
    format!("cov is not positive definite: smallest eigenvalue {low:.3e}.")
}

/// The refusal of a covariance of condition number `condition` above `max`.
pub fn ill_conditioned(condition: f64, max: f64) -> String {
    format!(
        "cov has condition number {condition:.3e} > max_condition={max:.1e}; whitening would \
         amplify the weakest eigen-channel's noise without bound."
    )
}
