//! The `C^2 x C^2` normal equations of `coil_noise_fit.estimate_covariance_from_nullspace`, the
//! one host step both backends end in: refuse an ill-conditioned matrix, solve, symmetrise.
//!
//! `normal[(i,k),(j,l)] = sum_q P_q[i,j] conj(P_q[k,l])` is a Gram matrix (Hermitian PSD), so its
//! singular values are its |eigenvalues| and one eigendecomposition gives both the condition
//! number the owner takes from `svdvals` and the solution `V diag(1/lambda) V^H rhs` the owner
//! takes from an LU solve; they agree to the conditioning, bounded at `max_condition`.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::linalg::{C64, Eigh};

/// `Sigma_n` of the null-space fit, row-major `(C, C)`, and the condition number of the normal matrix.
pub struct Solved {
    pub sigma: Vec<C64>,
    pub condition: f64,
}

/// `Sigma` from `normal` (`C^2 x C^2`, row-major) and `rhs` (`C^2`), `(Sigma + Sigma^H) / 2`.
///
/// Raises `UnidentifiableCovarianceError` (a `RuntimeError`) above `max_condition`: the sampled
/// null spaces do not span the coil space, so a direction of the covariance is unconstrained.
pub fn solve(normal: &[C64], rhs: &[C64], c: usize, max_condition: f64) -> Result<Solved> {
    let n = c * c;
    if normal.len() != n * n || rhs.len() != n {
        return Err(Error::Value(format!(
            "normal equations of {c} coils are ({n}, {n}) and ({n},), got {} and {} values",
            normal.len(),
            rhs.len()
        )));
    }
    if normal
        .iter()
        .chain(rhs)
        .any(|z| !(z.re.is_finite() && z.im.is_finite()))
    {
        return Err(Error::Value(
            "the null-space normal equations are not finite (non-finite k-space)".into(),
        ));
    }
    let (mut lam, mut v) = (vec![0f64; n], vec![C64::default(); n * n]);
    Eigh::new(n).run(normal, &mut lam, &mut v)?;
    let (lo, hi) = lam.iter().fold((f64::INFINITY, 0f64), |(a, b), &l| {
        (a.min(l.abs()), b.max(l.abs()))
    });
    let condition = if lo > 0.0 { hi / lo } else { f64::INFINITY };
    if condition > max_condition {
        return Err(Error::Runtime(format!(
            "UnidentifiableCovarianceError: normal matrix condition number {condition:.3e} exceeds \
             {max_condition:.0e}: the sampled null spaces do not span the coil space, so at least \
             one direction of the covariance is unconstrained. This happens when the coil \
             sensitivities are near-parallel over the scored region -- widen the support, or keep \
             the measured constant for this scan."
        )));
    }
    let mut x = vec![C64::default(); n];
    for j in 0..n {
        let coef = (0..n).map(|i| v[i * n + j].conj() * rhs[i]).sum::<C64>() / lam[j];
        for (i, xi) in x.iter_mut().enumerate() {
            *xi += v[i * n + j] * coef;
        }
    }
    let sigma = (0..n)
        .map(|ik| {
            let (i, k) = (ik / c, ik % c);
            (x[ik] + x[k * c + i].conj()) * 0.5
        })
        .collect();
    Ok(Solved { sigma, condition })
}
