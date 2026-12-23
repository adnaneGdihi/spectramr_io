//! A term `g(K x)` of the objective: a [`Split`] that can be evaluated.

use super::super::reg::l1::L1;
use super::super::reg::{Prox, Split};
use super::super::space::{num, per};
use crate::core::error::Result;
use crate::solvers::Backend;

pub trait Term<S: Backend>: Split<S> {
    /// `out = g(u)`, the weight included, for `u = K x`; `u` may be overwritten.
    fn value_of(&mut self, s: &S, u: &mut S::Vector, out: &S::Scalars) -> Result<()>;

    /// `out += rho K^H K v`, through `u = K v` and `image = K^H u` unless the term has a shorter way.
    fn add_normal(
        &mut self,
        s: &S,
        rho: &S::Scalars,
        v: &S::Vector,
        (u, image): (&mut S::Vector, &mut S::Vector),
        out: &mut S::Vector,
    ) -> Result<()> {
        self.analyse(s, v, u)?;
        self.synthesise(s, u, image)?;
        s.axpby(per(rho), image, num(1.0), out)
    }
}

impl<S: Backend> Term<S> for L1<S> {
    fn value_of(&mut self, s: &S, u: &mut S::Vector, out: &S::Scalars) -> Result<()> {
        Prox::value(self, s, u, out)
    }
}
