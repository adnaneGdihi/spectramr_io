//! Linear operators `A` from an item's image vector to its data, written against [`Space`].
//!
//! An operator takes its scratch from the space when it is built. What it needs from the backend
//! and [`Space`] lacks is a method of its lane's `Ops`.

use super::space::Space;
use crate::core::error::Result;

pub mod sense;
pub mod shots;
pub mod unit;

pub trait Operator<S: Space> {
    /// Elements of one item's image vector.
    fn image_len(&self) -> usize;
    /// Elements of one item's data.
    fn data_len(&self) -> usize;
    /// `y = A x`.
    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()>;
    /// `x = A^H y`.
    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()>;
    /// The right-hand side of the normal equations for measured data `y`: [`Operator::adjoint`],
    /// unless `A` holds weights that `y` has not been multiplied by yet.
    fn rhs(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.adjoint(s, y, x)
    }
    /// `out = A^H A x`, fused where the operator allows; `out` is overwritten.
    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()>;
    /// `out = ||A x - y||^2`, or `||A 0 - y||^2` without `x`, over the samples `A` measures.
    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()>;
    /// An upper bound on `||A||^2` into `out`, when one is known in closed form: `false` (and
    /// `out` untouched) sends the caller to `algo::power`.
    fn bound(&mut self, s: &S, out: &S::Scalars) -> Result<bool>;
}

/// A nonlinear forward model `G` of unknowns `x`, for Gauss-Newton and Levenberg-Marquardt. At the
/// point last given to [`NonlinOp::linearise`], `jvp` is its Jacobian `J` and `vjp` the adjoint, for
/// the real inner product `Re <a, b>`, so `J^H J` is a normal operator for `algo::cg`.
///
/// It composes: with `M` a signal model from parameters to images and `A` an [`Operator`],
/// `G = A M` has `apply = A(M(x))`, `jvp = A(J d)` and `vjp = J^H (A^H r)`, and a pixelwise fit is
/// `M` alone. A model with real unknowns keeps them in the real part and returns `vjp` there.
pub trait NonlinOp<S: Space> {
    /// Elements of one item's unknowns.
    fn unknowns_len(&self) -> usize;
    /// Elements of one item's data.
    fn data_len(&self) -> usize;
    /// [`linearise`](Self::linearise) at `x`, then `apply` there; a model may share what the two
    /// compute.
    fn linearise_apply(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.linearise(s, x)?;
        self.apply(s, x, y)
    }
    /// `y = G(x)`.
    fn apply(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()>;
    /// Fixes the point of `jvp` and `vjp`, keeping what they need of it.
    fn linearise(&mut self, s: &S, x: &S::Vector) -> Result<()>;
    /// `y = J d`.
    fn jvp(&mut self, s: &S, d: &S::Vector, y: &mut S::Vector) -> Result<()>;
    /// `x = J^H r`.
    fn vjp(&mut self, s: &S, r: &S::Vector, x: &mut S::Vector) -> Result<()>;
    /// `x = J^H J d`; `between` is scratch of [`data_len`](Self::data_len). A model may fuse the
    /// two, which changes the rounding.
    fn normal(
        &mut self,
        s: &S,
        d: &S::Vector,
        x: &mut S::Vector,
        between: &mut S::Vector,
    ) -> Result<()> {
        self.jvp(s, d, between)?;
        self.vjp(s, between, x)
    }
}
