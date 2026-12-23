//! Lane: reweighted and training-weighted least squares, for dynamic (k-t) imaging.
//!
//! Every method solves `argmin_q 1/2 ||A x - y||^2 + lam/2 ||q||^2`, `x = x_ref + F^H W q`, by
//! conjugate gradients: `F` is the identity or the DFT along the frames, `W` a real diagonal
//! ([`weighted::Weighted`]). They differ in where `W` comes from: the last iterate
//! ([`irls`], FOCUSS) or training data ([`kt_blast`]).
//!
//! [`grasp`] is the lane's non-Cartesian method: temporal total variation, a trajectory per frame.
//!
//! The backend operations are [`Ops`], here for the host (`host.rs`) and in
//! `backend/cuda/solvers/dynamic.rs` for CUDA.

use super::lowrank;
use super::space::Coef;
use crate::core::error::Result;

mod grasp;
mod host;
mod irls;
mod irls_image;
mod kt_blast;
mod kt_focuss;
mod lattice;
mod temporal_tv;
mod weighted;

/// Complex64 elements that hold `n` packed float32 weights.
pub fn packed(n: usize) -> usize {
    n.div_ceil(2)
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
    /// Every item of `y` becomes that of `x`, which holds one item or all.
    fn share(&self, x: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
}

super::methods::methods! {irls_image, kt_focuss, kt_blast, grasp}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_grasp;
