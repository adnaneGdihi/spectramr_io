//! Lane: reweighted and training-weighted least squares, for dynamic (k-t) imaging.
//!
//! Every method solves `argmin_q 1/2 ||A x - y||^2 + lam/2 ||q||^2`, `x = x_ref + F^H W q`, by
//! conjugate gradients: `F` is the identity, the DFT along the frames or the components of a series, `W` a real diagonal
//! ([`weighted::Weighted`]). They differ in where `W` comes from: the last iterate
//! ([`irls`], FOCUSS) or training data ([`kt_blast`], [`kt_pca`]).
//!
//! The methods with a total variation along the frames ([`grasp`], [`xd_grasp`], [`kt_slr`],
//! [`complex_difference`]) share one run, [`primal_dual`].
//!
//! The backend operations are [`Ops`], here for the host (`host.rs`) and in
//! `backend/cuda/solvers/dynamic.rs` for CUDA.

use super::lowrank;
use super::space::{C32, Coef, Corner};
use crate::core::error::Result;

mod along;
mod complex_difference;
pub(in crate::solvers) mod differences;
mod grasp;
mod host;
mod irls;
mod irls_image;
mod kt_blast;
mod kt_focuss;
mod kt_pca;
mod kt_slr;
mod lattice;
mod primal_dual;
mod storm;
mod storm_nufft;
mod trained;
mod weighted;
mod xd_grasp;

/// Complex64 elements that hold `n` packed float32 weights.
pub fn packed(n: usize) -> usize {
    n.div_ceil(2)
}

/// The power of [`Ops::smooth_power`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Smooth {
    /// `-1/2`: the weight of `x` in the gradient of `sum sqrt(|x|^2 + eps)`.
    Weight = 0,
    /// `1/4`, whose squares sum to that value.
    Root = 1,
}

/// What this lane needs from a backend beyond [`lowrank::Ops`]. Weights an iteration writes are a
/// vector of [`packed`] elements per item.
pub trait Ops: lowrank::Ops {
    /// `w = (|x| / scale)^p` and `q = x / w`, both 0 where `w` is below the least normal float32.
    fn power_weights(
        &self,
        p: f64,
        scale: &Self::Scalars,
        x: &Self::Vector,
        w: &mut Self::Vector,
        q: &mut Self::Vector,
    ) -> Result<()>;
    /// `y = w x + k z` per element.
    fn weigh_add(
        &self,
        w: &Self::Vector,
        x: &Self::Vector,
        k: Coef<Self::Scalars>,
        z: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
    /// `w = (|x|^2 + eps)^p` with `p` of `kind`, 0 in `corner` of every plane.
    fn smooth_power(
        &self,
        kind: Smooth,
        eps: &Self::Scalars,
        plane: (usize, usize),
        corner: Corner,
        x: &Self::Vector,
        w: &mut Self::Vector,
    ) -> Result<()>;
    /// `y` = every `(h, w)` plane of `x` moved round by `by`: `y[r + by.0, c + by.1] = x[r, c]`.
    fn roll(
        &self,
        plane: (usize, usize),
        by: (usize, usize),
        x: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
    /// The `len` elements of a small matrix that all items share, on the host: a sync on CUDA, so
    /// for setup only. `None` while measuring.
    fn matrix(&self, m: &Self::Vector, len: usize) -> Result<Option<Vec<C32>>>;

    /// `x = z` where `|x| <= limit`, `limit` per item.
    fn seed(&self, limit: &Self::Scalars, z: &Self::Vector, x: &mut Self::Vector) -> Result<()>;
    /// Every item of `y` becomes that of `x`, which holds one item or all.
    fn share(&self, x: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
}

super::methods::methods! {irls_image, kt_focuss, kt_blast, grasp, xd_grasp, complex_difference, kt_slr, storm, storm_nufft, kt_pca}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_grasp;
