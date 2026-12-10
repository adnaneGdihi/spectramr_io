//! The `coil_covariance` input of D44 `correlated_coil_noise` (`receive_noise.coil_noise_factor`):
//! a `C x C` Hermitian matrix in any units, checked as the owner (`torch.allclose(Σ, Σ^H)`,
//! rtol 1e-5, atol 1e-8), normalised to unit mean diagonal and factored by
//! [`cholesky_herm`] in float64, then rounded to complex64 as `chol.to(k.dtype)`. Equivalence:
//! the factor in float64 against LAPACK `zpotrf` on a small matrix (the last bit of a sum), far
//! inside the op's `FFT_RTOL`.

use super::super::core::error::{Error, Result};
use super::super::kernels::linalg::chol::cholesky_herm;
use super::C32;
use super::inputs::Input;

pub(super) fn coil_noise_factor(a: &Input, c: usize) -> Result<Vec<C32>> {
    if a.shape != [c, c] {
        return Err(Error::Value(format!(
            "coil_covariance must be {c} x {c} for {c} coils, got {:?}",
            a.shape
        )));
    }
    let cov = a.complex();
    let hermitian = (0..c * c).all(|i| {
        let (x, y) = (cov[i], cov[(i % c) * c + i / c].conj());
        crate::kernels::math::exact::cabs(x - y)
            <= 1e-8 + 1e-5 * crate::kernels::math::exact::cabs(y)
    });
    if !hermitian {
        return Err(Error::Value("coil_covariance must be Hermitian".into()));
    }
    let mean = (0..c).map(|i| cov[i * c + i].re).sum::<f64>() / c as f64;
    let norm: Vec<_> = cov.iter().map(|z| z / mean).collect();
    let l = cholesky_herm(&norm, c)
        .map_err(|e| Error::Value(format!("coil_covariance must be positive definite: {e}")))?;
    Ok(l.iter()
        .map(|z| C32::new(z.re as f32, z.im as f32))
        .collect())
}
