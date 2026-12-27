//! What a row of the Levenberg-Marquardt engine gives [`super::cpu_lm`].

use super::super::space::C32;
use super::jobs::{MAX_LM, MAX_P};

pub type Theta = [f64; MAX_LM];
pub type Carry = [f64; 2];
pub type Normal = [[f64; MAX_P]; MAX_P];

/// The first four of a [`Theta`], the rest 0.
#[inline(always)]
pub fn wide(v: [f64; 4]) -> Theta {
    let mut t = [0.0; MAX_LM];
    t[..4].copy_from_slice(&v);
    t
}

/// A model is one row: its data, its starting point, its value and Jacobian, and its maps.
pub trait Model: Copy + Sync {
    const P: usize;
    /// Residuals of one sample, at most 2.
    const R: usize;
    /// Fit the data divided by their largest magnitude; false where the bounds are absolute.
    const NORMALISE: bool = true;
    /// Real residuals.
    fn rows(&self) -> usize;
    /// The fitted reals of one voxel.
    fn data<F: Fn(usize) -> C32>(&self, sample: F, z: &mut [f64]);
    /// Keeps what depends on the voxel and no iteration changes.
    fn at_voxel(&mut self, _aux: f64) {}
    /// The initialiser, which may keep other starts for [`Model::alias`]; false when it failed and
    /// `theta` is only a fallback.
    fn start(&mut self, z: &[f64], theta: &mut Theta) -> bool;
    /// Arithmetic of [`Model::start`] per voxel, to size the runs of the pixel loop.
    fn start_work(&self) -> usize {
        0
    }
    /// `f(theta)` of the `R` rows of sample `k` and their derivatives. Samples are asked for in
    /// order from `k = 0`, so that a convolution can keep its sums in `carry`.
    fn sample(&self, theta: &Theta, k: usize, carry: &mut Carry, jac: &mut [Theta; 2]) -> [f64; 2];
    /// `||r||^2`, with `J^T J` (lower) and `J^T r`: one [`Model::sample`] at a time, unless the
    /// model has all samples at once.
    #[inline(always)]
    fn normal(&self, theta: &Theta, z: &[f64], out: (&mut Normal, &mut [f64; MAX_P])) -> f64 {
        super::cpu_lm::assemble(self, theta, z, out)
    }
    /// Bounds that depend on the voxel.
    fn bounds(&self, _lo: &mut Theta) {}
    /// Other minima the data cannot tell from `theta` at a glance.
    fn aliases(&self) -> usize {
        0
    }
    /// The start of alias `i`.
    fn alias(&self, _z: &[f64], _i: usize) -> Theta {
        [0.0; MAX_LM]
    }
    /// Whether two fits are the same minimum.
    fn same(&self, _a: &Theta, _b: &Theta) -> bool {
        true
    }
    /// The representative of `theta` among its exact equivalents.
    fn canonical(&self, _theta: &mut Theta) {}
    /// The maps from `theta` and the data's scale.
    fn maps(&self, theta: &Theta, scale: f64, maps: &mut Theta);
    /// The variances of the maps from the covariance of `theta`.
    fn variances(&self, theta: &Theta, cov: &[[f64; MAX_P]; MAX_LM], scale: f64, var: &mut Theta);
}
