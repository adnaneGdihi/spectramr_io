//! Dense complex linear algebra of the coil operations (SPEC-DATA-PLANE-001 §4, "dense LA").
//!
//! - [`chol::cholesky`]: the lower Cholesky factor of a small real SPD matrix; `cholesky_band`
//!   and `solve_band` the same recurrence on a band matrix.
//! - [`eig()`]: the eigendecomposition of a small general complex matrix.
//! - [`eigh::Eigh`]: the one Hermitian eigendecomposition (Householder + implicit QL, float64).
//! - [`gram`]: `x x^H / count` over coil rows, float64 accumulation in a fixed leaf order.
//! - [`inv`]: the inverse of a small complex128 matrix, singly or in a batch, and `a x = b`.
//! - [`mix`]: a `K x C` coil mixing `y = M x` along the coil axis (whitening and compression).
//! - [`ortho`]: orthonormal columns of a tall matrix through the Cholesky factor of its Gram.
//! - [`spd::Spd`]: the vectorised factor and solves of a larger positive-definite system.
//! - [`zca`]: `Sigma^{-1/2}`, `Sigma^{1/2}` and the condition of a noise covariance.
//!
//! Coil data is `(pre, C, post)`, read through [`Planes`]: complex elements, or the interleaved
//! real layout (channel `2k` the real and `2k + 1` the imaginary plane of coil `k`, the owners'
//! `0::2` / `1::2` pairing). The 3x3 routines of `interp/svd.rs` (a statement-order LINPACK port,
//! bitwise ITK) and `sample/geometry.rs` (a 3x3 Jacobi matched to nibabel) stay separate: a general
//! routine cannot reproduce their rounding, which their goldens pin.

pub mod chol;
pub mod eig;
pub mod eigh;
pub mod gram;
pub mod gram_tile;
pub mod inv;
pub mod mix;
pub mod ortho;
pub mod spd;
pub mod zca;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_eig;
#[cfg(test)]
mod tests_eigh;
#[cfg(test)]
mod tests_eigh_ortho;
#[cfg(test)]
mod tests_eigh_subspace;
#[cfg(test)]
mod tests_eigh_top;
#[cfg(test)]
mod tests_gram_tile;
#[cfg(test)]
mod tests_inv;

pub use eig::eig;
pub use eigh::keep_threshold;
pub use eigh::{C64, Eigh, fix_phase};

use super::super::core::error::{Error, Result};
use num_complex::Complex;

/// Read-only coil data of shape `(pre, coils, post)`.
#[derive(Clone, Copy)]
pub enum Planes<'a, T> {
    Complex(&'a [Complex<T>]),
    /// `(pre, 2 coils, post)` reals: coil `k` is the planes `2k` (re) and `2k + 1` (im).
    Pairs(&'a [T]),
}

/// One coil row over the post axis.
#[derive(Clone, Copy)]
pub enum Row<'a, T> {
    Complex(&'a [Complex<T>]),
    Pairs(&'a [T], &'a [T]),
}

impl<'a, T> Planes<'a, T> {
    /// Elements per coil row times rows, checked against `(pre, coils, post)`.
    pub fn check(&self, pre: usize, coils: usize, post: usize) -> Result<()> {
        let (len, per) = match self {
            Self::Complex(x) => (x.len(), 1),
            Self::Pairs(x) => (x.len(), 2),
        };
        if pre
            .checked_mul(coils)
            .and_then(|v| v.checked_mul(per * post))
            != Some(len)
        {
            return Err(Error::Value(format!(
                "coil data of {len} values is not ({pre}, {} , {post})",
                per * coils
            )));
        }
        Ok(())
    }

    pub fn row(&self, p: usize, c: usize, coils: usize, post: usize) -> Row<'a, T> {
        match *self {
            Self::Complex(x) => {
                let s = (p * coils + c) * post;
                Row::Complex(&x[s..s + post])
            }
            Self::Pairs(x) => {
                let s = (p * 2 * coils + 2 * c) * post;
                Row::Pairs(&x[s..s + post], &x[s + post..s + 2 * post])
            }
        }
    }
}

/// Writable coil data of shape `(pre, coils, post)`, the layouts of [`Planes`].
pub enum PlanesMut<'a, T> {
    Complex(&'a mut [Complex<T>]),
    Pairs(&'a mut [T]),
}

impl<T> PlanesMut<'_, T> {
    pub fn check(&self, pre: usize, coils: usize, post: usize) -> Result<()> {
        match self {
            Self::Complex(x) => Planes::Complex(&x[..]).check(pre, coils, post),
            Self::Pairs(x) => Planes::Pairs(&x[..]).check(pre, coils, post),
        }
    }
}
