//! A term `g(K x)` of the objective: a [`Split`] that can be evaluated.

use super::super::reg::Split;
use crate::solvers::Backend;
use crate::core::error::Result;

pub trait Term<S: Backend>: Split<S> {
    /// `out = g(u)`, the weight included, for `u = K x`; `u` may be overwritten.
    fn value_of(&mut self, s: &S, u: &mut S::Vector, out: &S::Scalars) -> Result<()>;
}
