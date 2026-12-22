//! Linear operators `A` from an item's image vector to its data, written against [`Space`].
//!
//! A lane adds an operator as one file here with a type implementing [`Operator`], plus its `mod`
//! line below. It takes its scratch from the space when it is built. What it needs from the
//! backend and [`Space`] lacks becomes a new `Space` method, appended at the end of the trait and
//! of its two implementations.

use super::space::Space;
use crate::core::error::Result;

pub mod sense;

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
